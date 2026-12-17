//! Relocate both code addresses and references between DWARF sections.
//! The linker can concatenate debug sections from multiple input objects.
use super::{Error, Result};
use crate::v2::{
    cranelift_backend::{DebugType, FunctionLines},
    modules::DebugSource,
};
use cranelift_object::{
    object::{self, write::Relocation},
    ObjectProduct,
};
use gimli::{
    write::{
        self, Address, AttributeValue, DwarfUnit, EndianVec, Expression, FileId, LineProgram,
        LineString, Range, RangeList, RelocateWriter, RelocationTarget, Sections, UnitEntryId,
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

fn source_file_and_line(sources: &[DebugSource], files: &[FileId], source: u32) -> (FileId, u64) {
    let source = source as usize;
    let index = sources
        .partition_point(|s| s.base <= source)
        .saturating_sub(1);
    let line = 1 + sources[index].newlines.partition_point(|&n| n < source) as u64;
    (files[index], line)
}

fn ensure_type(
    dwarf: &mut DwarfUnit,
    cache: &mut HashMap<DebugType, UnitEntryId>,
    ty: DebugType,
) -> UnitEntryId {
    if let Some(&id) = cache.get(&ty) {
        return id;
    }
    let root = dwarf.unit.root();
    let id = match ty {
        DebugType::I64 => {
            let id = dwarf.unit.add(root, gimli::DW_TAG_base_type);
            let entry = dwarf.unit.get_mut(id);
            entry.set(gimli::DW_AT_name, AttributeValue::String(b"i64".to_vec()));
            entry.set(
                gimli::DW_AT_encoding,
                AttributeValue::Encoding(gimli::DW_ATE_signed),
            );
            entry.set(gimli::DW_AT_byte_size, AttributeValue::Data1(8));
            id
        }
        DebugType::F64 => {
            let id = dwarf.unit.add(root, gimli::DW_TAG_base_type);
            let entry = dwarf.unit.get_mut(id);
            entry.set(gimli::DW_AT_name, AttributeValue::String(b"f64".to_vec()));
            entry.set(
                gimli::DW_AT_encoding,
                AttributeValue::Encoding(gimli::DW_ATE_float),
            );
            entry.set(gimli::DW_AT_byte_size, AttributeValue::Data1(8));
            id
        }
        DebugType::Bool => {
            let id = dwarf.unit.add(root, gimli::DW_TAG_base_type);
            let entry = dwarf.unit.get_mut(id);
            entry.set(gimli::DW_AT_name, AttributeValue::String(b"bool".to_vec()));
            entry.set(
                gimli::DW_AT_encoding,
                AttributeValue::Encoding(gimli::DW_ATE_boolean),
            );
            entry.set(gimli::DW_AT_byte_size, AttributeValue::Data1(1));
            id
        }
        DebugType::CStr => {
            let char_id = dwarf.unit.add(root, gimli::DW_TAG_base_type);
            let char_entry = dwarf.unit.get_mut(char_id);
            char_entry.set(gimli::DW_AT_name, AttributeValue::String(b"char".to_vec()));
            char_entry.set(
                gimli::DW_AT_encoding,
                AttributeValue::Encoding(gimli::DW_ATE_unsigned_char),
            );
            char_entry.set(gimli::DW_AT_byte_size, AttributeValue::Data1(1));

            let ptr_id = dwarf.unit.add(root, gimli::DW_TAG_pointer_type);
            let ptr_entry = dwarf.unit.get_mut(ptr_id);
            ptr_entry.set(gimli::DW_AT_byte_size, AttributeValue::Data1(8));
            ptr_entry.set(gimli::DW_AT_type, AttributeValue::UnitRef(char_id));
            ptr_id
        }
    };
    cache.insert(ty, id);
    id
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
    let mut type_ids = HashMap::new();
    for (symbol, function) in functions.iter().enumerate() {
        let code = product.object.symbol(product.function_symbol(function.id));
        let size = code.size;
        let begin = Address::Symbol { symbol, addend: 0 };
        let return_type_id = function
            .return_type
            .map(|ty| ensure_type(&mut dwarf, &mut type_ids, ty));
        let mut frame_base = Expression::new();
        frame_base.op_reg(gimli::X86_64::RBP);
        // GDB needs a function scope to resolve file:line breakpoints.
        let id = dwarf.unit.add(dwarf.unit.root(), gimli::DW_TAG_subprogram);
        let entry = dwarf.unit.get_mut(id);
        entry.set(gimli::DW_AT_name, AttributeValue::String(code.name.clone()));
        entry.set(gimli::DW_AT_low_pc, AttributeValue::Address(begin));
        entry.set(gimli::DW_AT_high_pc, AttributeValue::Udata(size));
        entry.set(gimli::DW_AT_frame_base, AttributeValue::Exprloc(frame_base));
        if let Some(type_id) = return_type_id {
            entry.set(gimli::DW_AT_type, AttributeValue::UnitRef(type_id));
        }
        for var in &function.variables {
            let type_id = ensure_type(&mut dwarf, &mut type_ids, var.ty);
            let (decl_file, decl_line) = source_file_and_line(sources, &files, var.decl_source);
            let tag = if var.is_param {
                gimli::DW_TAG_formal_parameter
            } else {
                gimli::DW_TAG_variable
            };
            let var_id = dwarf.unit.add(id, tag);
            let var_entry = dwarf.unit.get_mut(var_id);
            var_entry.set(
                gimli::DW_AT_name,
                AttributeValue::String(var.name.as_bytes().to_vec()),
            );
            var_entry.set(gimli::DW_AT_type, AttributeValue::UnitRef(type_id));
            var_entry.set(
                gimli::DW_AT_decl_file,
                AttributeValue::FileIndex(Some(decl_file)),
            );
            var_entry.set(gimli::DW_AT_decl_line, AttributeValue::Udata(decl_line));
            let mut loc = Expression::new();
            loc.op_fbreg(var.fb_offset);
            var_entry.set(gimli::DW_AT_location, AttributeValue::Exprloc(loc));
        }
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
            let (file, line_number) = source_file_and_line(sources, &files, source);
            let row = program.row();
            row.file = file;
            row.line = line_number;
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
