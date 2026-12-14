//! Relocate both code addresses and references between DWARF sections.
//! The linker can concatenate debug sections from multiple input objects.
use super::{Error, Result};
use crate::v2::{cranelift_backend::FunctionLines, modules::DebugSource};
use cranelift_object::{
    object::{self, write::Relocation},
    ObjectProduct,
};
use gimli::{
    write::{
        self, Address, AttributeValue, DwarfUnit, EndianVec, LineProgram, LineString, Range,
        RangeList, RelocateWriter, RelocationTarget, Sections,
    },
    Encoding, Format, LittleEndian,
};
use std::collections::HashMap;

#[derive(Clone)]
struct Section {
    bytes: EndianVec<LittleEndian>,
    relocations: Vec<write::Relocation>,
}

impl RelocateWriter for Section {
    type Writer = EndianVec<LittleEndian>;
    fn writer(&self) -> &Self::Writer {
        &self.bytes
    }
    fn writer_mut(&mut self) -> &mut Self::Writer {
        &mut self.bytes
    }
    fn relocate(&mut self, relocation: write::Relocation) {
        self.relocations.push(relocation);
    }
}

pub(super) fn emit(
    product: &mut ObjectProduct,
    sources: &[DebugSource],
    functions: &[FunctionLines],
) -> Result<()> {
    if product.object.format() != object::BinaryFormat::Elf
        || !cfg!(all(target_endian = "little", target_pointer_width = "64"))
    {
        return Err(Error::new(
            "build --debug requires a 64-bit little-endian ELF target",
        ));
    }
    if functions.is_empty() {
        return Err(Error::new(
            "no source locations available for build --debug",
        ));
    }
    let encoding = Encoding {
        format: Format::Dwarf32,
        version: 4,
        address_size: 8,
    };
    let mut dwarf = DwarfUnit::new(encoding);
    let name = sources[0].path.as_os_str().as_encoded_bytes().to_vec();
    let mut program = LineProgram::new(
        encoding,
        Default::default(),
        LineString::String(b".".to_vec()),
        None,
        LineString::String(name.clone()),
        None,
    );
    let mut files = Vec::new();
    for source in sources {
        let path = LineString::String(source.path.as_os_str().as_encoded_bytes().to_vec());
        files.push(program.add_file(path, program.default_directory(), None));
    }
    let mut ranges = Vec::new();
    for (symbol, function) in functions.iter().enumerate() {
        let code = product.object.symbol(product.function_symbol(function.id));
        let size = code.size;
        let begin = Address::Symbol { symbol, addend: 0 };
        // GDB needs a function scope to resolve file:line breakpoints.
        let id = dwarf.unit.add(dwarf.unit.root(), gimli::DW_TAG_subprogram);
        let entry = dwarf.unit.get_mut(id);
        entry.set(gimli::DW_AT_name, AttributeValue::String(code.name.clone()));
        entry.set(gimli::DW_AT_low_pc, AttributeValue::Address(begin));
        entry.set(gimli::DW_AT_high_pc, AttributeValue::Udata(size));
        ranges.push(Range::StartEnd {
            begin,
            end: Address::Symbol {
                symbol,
                addend: size as i64,
            },
        });
        let mut sequence: Option<(u32, u32)> = None;
        for line in &function.rows {
            let (start, end, source) = (line.start, line.end, line.source);
            if sequence.map_or(true, |(_, cursor)| start != cursor) {
                if let Some((base, cursor)) = sequence {
                    program.end_sequence((cursor - base).into());
                }
                program.begin_sequence(Some(Address::Symbol {
                    symbol,
                    addend: start.into(),
                }));
                sequence = Some((start, start));
            }
            let (base, _) = sequence.expect("line sequence just started");
            let source = source as usize;
            let index = sources.partition_point(|s| s.base <= source) - 1;
            let row = program.row();
            row.file = files[index];
            row.line = 1 + sources[index].newlines.partition_point(|&n| n < source) as u64;
            row.address_offset = (start - base).into();
            program.generate_row();
            sequence = Some((base, end));
        }
        if let Some((base, cursor)) = sequence {
            program.end_sequence((cursor - base).into());
        }
    }
    dwarf.unit.line_program = program;
    let ranges = dwarf.unit.ranges.add(RangeList(ranges));
    let root = dwarf.unit.get_mut(dwarf.unit.root());
    root.set(gimli::DW_AT_name, AttributeValue::String(name));
    root.set(gimli::DW_AT_ranges, AttributeValue::RangeListRef(ranges));
    let mut sections = Sections::new(Section {
        bytes: EndianVec::new(LittleEndian),
        relocations: Vec::new(),
    });
    dwarf
        .write(&mut sections)
        .map_err(|e| Error::new(format!("DWARF generation failed: {e}")))?;
    let mut ids = HashMap::new();
    sections.for_each(|id, section| -> Result<()> {
        if !section.bytes.slice().is_empty() {
            let target = product.object.add_section(
                Vec::new(),
                id.name().as_bytes().to_vec(),
                object::SectionKind::Debug,
            );
            product
                .object
                .set_section_data(target, section.bytes.slice().to_vec(), 1);
            ids.insert(id, target);
        }
        Ok(())
    })?;
    sections.for_each(|id, section| -> Result<()> {
        for r in &section.relocations {
            let symbol = match r.target {
                RelocationTarget::Symbol(i) => product.function_symbol(functions[i].id),
                RelocationTarget::Section(s) => product.object.section_symbol(ids[&s]),
            };
            product
                .object
                .add_relocation(
                    ids[&id],
                    Relocation {
                        offset: r.offset as u64,
                        symbol,
                        addend: r.addend,
                        flags: object::RelocationFlags::Generic {
                            kind: object::RelocationKind::Absolute,
                            encoding: object::RelocationEncoding::Generic,
                            size: r.size * 8,
                        },
                    },
                )
                .map_err(|e| Error::new(format!("DWARF relocation failed: {e}")))?;
        }
        Ok(())
    })
}
