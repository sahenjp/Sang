//! Minimal x86-64 static linker used by `sangc v2 build`.
//!
//! The linker consumes the Cranelift object for one program plus the
//! freestanding runtime object embedded in the compiler. It deliberately
//! supports only the object shapes those inputs produce; unsupported
//! relocations or unresolved foreign symbols are diagnostics, not guesses.

use super::error::{Error, Result};
use object::read::{
    File as ObjectFile, Object, ObjectSection, ObjectSymbol, RelocationTarget, SectionIndex,
    SymbolIndex,
};
use object::{BinaryFormat, RelocationEncoding, RelocationKind, SectionKind, SymbolKind};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const ELF_BASE: u64 = 0x40_0000;
const PE_IMAGE_BASE: u64 = 0x40_0000;
const PAGE: u64 = 0x1000;
const PE_FILE_ALIGN: u64 = 0x200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetFormat {
    Elf,
    Pe,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum GroupKey {
    Text,
    Rodata,
    Data,
    Bss,
    Debug(String),
}

impl GroupKey {
    fn alloc_fixed() -> [Self; 4] {
        [Self::Text, Self::Rodata, Self::Data, Self::Bss]
    }
}

#[derive(Clone, Debug)]
struct Reloc {
    offset: u64,
    kind: RelocationKind,
    encoding: RelocationEncoding,
    size: u8,
    target: RelocationTarget,
    subtractor: Option<SymbolIndex>,
    addend: i64,
    implicit_addend: bool,
}

#[derive(Debug)]
struct InputSection {
    object: usize,
    index: SectionIndex,
    name: String,
    data: Vec<u8>,
    mem_size: u64,
    align: u64,
    kind: SectionKind,
    relocs: Vec<Reloc>,
}

#[derive(Clone, Debug)]
struct InputSymbol {
    name: String,
    section: Option<SectionIndex>,
    value: u64,
    size: u64,
    kind: SymbolKind,
    global: bool,
    weak: bool,
    undefined: bool,
    common: bool,
}

#[derive(Debug)]
struct InputImage {
    format: BinaryFormat,
    sections: Vec<InputSection>,
    symbols: Vec<InputSymbol>,
    symbol_pos: HashMap<usize, usize>,
}

fn extract_object(bytes: &[u8], object_index: usize, what: &str) -> Result<InputImage> {
    let file =
        ObjectFile::parse(bytes).map_err(|e| Error::new(format!("invalid {what} object: {e}")))?;
    let mut sections = Vec::new();
    for section in file.sections() {
        let name = section.name().unwrap_or("").to_owned();
        let data = section
            .data()
            .map_err(|e| Error::new(format!("object section {name}: {e}")))?
            .to_vec();
        let relocs = section
            .relocations()
            .map(|(offset, relocation)| Reloc {
                offset,
                kind: relocation.kind(),
                encoding: relocation.encoding(),
                size: relocation.size(),
                target: relocation.target(),
                subtractor: relocation.subtractor(),
                addend: relocation.addend(),
                implicit_addend: relocation.has_implicit_addend(),
            })
            .collect();
        sections.push(InputSection {
            object: object_index,
            index: section.index(),
            name,
            data,
            mem_size: section.size(),
            align: section.align().max(1),
            kind: section.kind(),
            relocs,
        });
    }
    let mut symbols = Vec::new();
    let mut symbol_pos = HashMap::new();
    for symbol in file.symbols() {
        let position = symbols.len();
        symbol_pos.insert(symbol.index().0, position);
        symbols.push(InputSymbol {
            name: symbol.name().unwrap_or("").to_owned(),
            section: symbol.section_index(),
            value: symbol.address(),
            size: symbol.size(),
            kind: symbol.kind(),
            global: symbol.is_global(),
            weak: symbol.is_weak(),
            undefined: symbol.is_undefined(),
            common: symbol.is_common(),
        });
    }
    Ok(InputImage {
        format: file.format(),
        sections,
        symbols,
        symbol_pos,
    })
}

#[derive(Clone, Debug)]
struct Piece {
    object: usize,
    group: GroupKey,
    offset: u64,
}

#[derive(Debug)]
struct Group {
    data: Vec<u8>,
    align: u64,
}

impl Group {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            align: 1,
        }
    }

    fn reserve(&mut self, size: u64, align: u64) -> Result<u64> {
        let align = align.max(1);
        let offset = align_to(self.data.len() as u64, align)?;
        self.align = self.align.max(align);
        let end = offset
            .checked_add(size)
            .ok_or_else(|| Error::new("section layout overflow"))?;
        let len = usize::try_from(end).map_err(|_| Error::new("section layout overflow"))?;
        resize_vec(&mut self.data, len);
        Ok(offset)
    }

    fn append_input(&mut self, section: &InputSection) -> Result<u64> {
        let size = section.mem_size.max(section.data.len() as u64);
        let offset = self.reserve(size, section.align)?;
        if !section.data.is_empty() {
            let start =
                usize::try_from(offset).map_err(|_| Error::new("section layout overflow"))?;
            let end = start
                .checked_add(section.data.len())
                .ok_or_else(|| Error::new("section layout overflow"))?;
            self.data[start..end].copy_from_slice(&section.data);
        }
        Ok(offset)
    }
}

fn resize_vec(vec: &mut Vec<u8>, len: usize) {
    if vec.len() < len {
        vec.resize(len, 0);
    }
}

fn align_to(value: u64, align: u64) -> Result<u64> {
    if !align.is_power_of_two() {
        return Err(Error::new(format!(
            "unsupported non-power-of-two alignment {align}"
        )));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|value| value & !mask)
        .ok_or_else(|| Error::new("section layout overflow"))
}

fn patch_bounds_ok(section_len: usize, offset: u64, width: usize) -> bool {
    width <= 8 && width <= section_len && offset <= (section_len - width) as u64
}

fn patch_bytes(data: &mut [u8], offset: u64, value: u64, bytes: usize) -> Result<()> {
    if !patch_bounds_ok(data.len(), offset, bytes) {
        return Err(Error::new("relocation outside section"));
    }
    let start = usize::try_from(offset).map_err(|_| Error::new("relocation outside section"))?;
    let end = start + bytes;
    data[start..end].copy_from_slice(&value.to_le_bytes()[..bytes]);
    Ok(())
}

fn write_at(output: &mut Vec<u8>, offset: u64, bytes: &[u8]) {
    let start = offset as usize;
    resize_vec(output, start + bytes.len());
    output[start..start + bytes.len()].copy_from_slice(bytes);
}

fn read_sign_extended(data: &[u8], offset: u64, bits: u8) -> Result<i64> {
    let bytes = usize::from(bits / 8);
    if bytes == 0 || bytes > 8 || bits % 8 != 0 {
        return Err(Error::new("unsupported implicit relocation addend"));
    }
    if !patch_bounds_ok(data.len(), offset, bytes) {
        return Err(Error::new("implicit relocation addend outside section"));
    }
    let start = usize::try_from(offset)
        .map_err(|_| Error::new("implicit relocation addend outside section"))?;
    let mut value = 0u64;
    for (i, byte) in data[start..start + bytes].iter().enumerate() {
        value |= u64::from(*byte) << (i * 8);
    }
    let shift = 64 - bits;
    Ok(((value << shift) as i64) >> shift)
}

fn fits_signed_bits(value: i64, bits: u8) -> bool {
    if !(1..=64).contains(&bits) {
        return false;
    }
    let max = i64::MAX >> (64 - bits);
    (-max - 1..=max).contains(&value)
}

fn fits_unsigned_bits(value: u64, bits: u8) -> bool {
    (1..=64).contains(&bits) && value <= u64::MAX >> (64 - bits)
}

fn fits(value: i128, bits: u8, signed: bool) -> bool {
    if signed {
        i64::try_from(value).is_ok_and(|value| fits_signed_bits(value, bits))
    } else {
        u64::try_from(value).is_ok_and(|value| fits_unsigned_bits(value, bits))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TargetKey {
    Symbol(usize, usize),
    Section(usize, usize),
    Absolute,
}

#[derive(Clone, Debug)]
struct Import {
    function: String,
    stub_offset: u64,
    iat_offset: u64,
    ilt_offset: u64,
    hint_offset: u64,
}

#[derive(Clone, Copy, Debug)]
struct ImportLayout {
    descriptor: u64,
    ilt_base: u64,
    iat_base: u64,
    dll_name: u64,
}

struct LinkImage {
    inputs: Vec<InputImage>,
    groups: BTreeMap<GroupKey, Group>,
    pieces: Vec<Piece>,
    piece_by_section: HashMap<(usize, usize), usize>,
    globals: HashMap<String, (usize, usize)>,
    got: HashMap<TargetKey, u64>,
    got_values: HashMap<TargetKey, u64>,
    imports: Vec<Import>,
    import_by_name: HashMap<String, usize>,
    import_layout: Option<ImportLayout>,
    addresses: BTreeMap<GroupKey, u64>,
    image_base: u64,
}

fn classify_section(section: &InputSection, target: TargetFormat) -> Option<GroupKey> {
    let name = section.name.as_str();
    if name == ".note.GNU-stack"
        || name == ".comment"
        || name == ".eh_frame"
        || name == ".pdata"
        || name == ".xdata"
        || name == ".drectve"
        || name.starts_with(".llvm")
    {
        return None;
    }
    if name.starts_with(".debug") {
        return match target {
            TargetFormat::Elf => Some(GroupKey::Debug(name.to_owned())),
            TargetFormat::Pe => None,
        };
    }
    match target {
        TargetFormat::Elf => {
            if name == ".text" || name.starts_with(".text.") || section.kind == SectionKind::Text {
                Some(GroupKey::Text)
            } else if name == ".rodata"
                || name.starts_with(".rodata.")
                || name == ".rdata"
                || matches!(
                    section.kind,
                    SectionKind::ReadOnlyData
                        | SectionKind::ReadOnlyDataWithRel
                        | SectionKind::ReadOnlyString
                )
            {
                Some(GroupKey::Rodata)
            } else if name == ".data"
                || name.starts_with(".data.")
                || section.kind == SectionKind::Data
            {
                Some(GroupKey::Data)
            } else if name == ".bss"
                || name.starts_with(".bss.")
                || section.kind == SectionKind::UninitializedData
            {
                Some(GroupKey::Bss)
            } else {
                None
            }
        }
        TargetFormat::Pe => match section.name.split('$').next().unwrap_or(name) {
            ".text" => Some(GroupKey::Text),
            ".rdata" => Some(GroupKey::Rodata),
            ".data" => Some(GroupKey::Data),
            ".bss" => Some(GroupKey::Bss),
            _ => None,
        },
    }
}

fn prepare_image(program: &[u8], runtimes: &[&[u8]], target: TargetFormat) -> Result<LinkImage> {
    let mut inputs = Vec::with_capacity(runtimes.len() + 1);
    inputs.push(extract_object(program, 0, "program")?);
    for (index, runtime) in runtimes.iter().enumerate() {
        inputs.push(extract_object(runtime, index + 1, &format!("runtime {index}"))?);
    }
    let expected = match target {
        TargetFormat::Elf => BinaryFormat::Elf,
        TargetFormat::Pe => BinaryFormat::Coff,
    };
    for input in &inputs {
        if input.format != expected {
            return Err(Error::new(format!(
                "object format {:?} does not match target {target:?}",
                input.format
            )));
        }
    }

    let mut groups = BTreeMap::new();
    for key in GroupKey::alloc_fixed() {
        groups.insert(key, Group::new());
    }
    let mut pieces = Vec::new();
    let mut piece_by_section = HashMap::new();
    for input in &inputs {
        for section in &input.sections {
            let Some(group_key) = classify_section(section, target) else {
                continue;
            };
            let group = groups.entry(group_key.clone()).or_insert_with(Group::new);
            let offset = group.append_input(section)?;
            let piece_index = pieces.len();
            pieces.push(Piece {
                object: section.object,
                group: group_key,
                offset,
            });
            piece_by_section.insert((section.object, section.index.0), piece_index);
        }
    }

    let mut globals: HashMap<String, (usize, usize)> = HashMap::new();
    for (object, input) in inputs.iter().enumerate() {
        for (position, symbol) in input.symbols.iter().enumerate() {
            if symbol.common {
                return Err(Error::new(format!(
                    "unsupported common symbol {}",
                    symbol.name
                )));
            }
            if symbol.undefined || !symbol.global || symbol.name.is_empty() {
                continue;
            }
            if globals
                .insert(symbol.name.clone(), (object, position))
                .is_some()
            {
                return Err(Error::new(format!("duplicate symbol {}", symbol.name)));
            }
        }
    }

    let mut image = LinkImage {
        inputs,
        groups,
        pieces,
        piece_by_section,
        globals,
        got: HashMap::new(),
        got_values: HashMap::new(),
        imports: Vec::new(),
        import_by_name: HashMap::new(),
        import_layout: None,
        addresses: BTreeMap::new(),
        image_base: match target {
            TargetFormat::Elf => ELF_BASE,
            TargetFormat::Pe => PE_IMAGE_BASE,
        },
    };
    scan_external_symbols(&mut image, target)?;
    scan_got_relocations(&mut image, target)?;
    Ok(image)
}

fn windows_import_name(name: &str) -> Option<String> {
    const KERNEL32: &[&str] = &[
        "CloseHandle",
        "CreateFileA",
        "CreateFileW",
        "CreateThread",
        "ExitProcess",
        "GetCommandLineA",
        "GetCommandLineW",
        "GetCurrentProcessId",
        "GetFileSizeEx",
        "GetLastError",
        "GetProcessHeap",
        "GetStdHandle",
        "HeapAlloc",
        "HeapFree",
        "HeapReAlloc",
        "MultiByteToWideChar",
        "ReadFile",
        "VirtualAlloc",
        "VirtualFree",
        "WaitForSingleObject",
        "WideCharToMultiByte",
        "WriteFile",
    ];
    let plain = name.strip_prefix("__imp_").unwrap_or(name);
    KERNEL32.contains(&plain).then(|| plain.to_owned())
}

fn scan_external_symbols(image: &mut LinkImage, target: TargetFormat) -> Result<()> {
    let mut needed = BTreeSet::new();
    let mut unresolved = Vec::new();
    for input in &image.inputs {
        for symbol in &input.symbols {
            if !symbol.undefined
                || symbol.name.is_empty()
                || image.globals.contains_key(&symbol.name)
            {
                continue;
            }
            match target {
                TargetFormat::Elf => unresolved.push(symbol.name.clone()),
                TargetFormat::Pe => {
                    if let Some(import) = windows_import_name(&symbol.name) {
                        needed.insert(import);
                    } else {
                        unresolved.push(symbol.name.clone());
                    }
                }
            }
        }
    }
    unresolved.sort();
    unresolved.dedup();
    if !unresolved.is_empty() {
        return Err(Error::new(format!(
            "unresolved extern C symbol {}",
            unresolved[0]
        )));
    }
    if target != TargetFormat::Pe || needed.is_empty() {
        return Ok(());
    }

    let names = needed.into_iter().collect::<Vec<_>>();
    let mut stub_offsets = Vec::new();
    for _ in &names {
        let text = image.groups.get_mut(&GroupKey::Text).expect("text group");
        let offset = text.reserve(6, 16)?;
        let at = offset as usize;
        text.data[at..at + 6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
        stub_offsets.push(offset);
    }

    let count = names.len() as u64;
    let (descriptor, ilt_base, iat_base, hint_offsets, dll_name) = {
        let rdata = image
            .groups
            .get_mut(&GroupKey::Rodata)
            .expect("rdata group");
        let descriptor = rdata.reserve(20 * 2, 8)?;
        let ilt_base = rdata.reserve(8 * (count + 1), 8)?;
        let iat_base = rdata.reserve(8 * (count + 1), 8)?;
        let mut hint_offsets = Vec::new();
        for name in &names {
            let offset = rdata.reserve(2 + name.len() as u64 + 1, 1)?;
            let at = offset as usize;
            rdata.data[at..at + 2].copy_from_slice(&0u16.to_le_bytes());
            rdata.data[at + 2..at + 2 + name.len()].copy_from_slice(name.as_bytes());
            hint_offsets.push(offset);
        }
        let dll_name = rdata.reserve("kernel32.dll".len() as u64 + 1, 1)?;
        let at = dll_name as usize;
        rdata.data[at..at + 12].copy_from_slice(b"kernel32.dll");
        (descriptor, ilt_base, iat_base, hint_offsets, dll_name)
    };

    for ((index, name), stub_offset) in names.iter().enumerate().zip(stub_offsets) {
        let import = Import {
            function: name.clone(),
            stub_offset,
            iat_offset: iat_base + index as u64 * 8,
            ilt_offset: ilt_base + index as u64 * 8,
            hint_offset: hint_offsets[index],
        };
        image
            .import_by_name
            .insert(name.clone(), image.imports.len());
        image.imports.push(import);
    }
    image.import_layout = Some(ImportLayout {
        descriptor,
        ilt_base,
        iat_base,
        dll_name,
    });
    // Ensure deterministic import ordering even if future collection order changes.
    image.imports.sort_by(|a, b| a.function.cmp(&b.function));
    image.import_by_name.clear();
    for (index, import) in image.imports.iter().enumerate() {
        image.import_by_name.insert(import.function.clone(), index);
    }
    Ok(())
}

fn scan_got_relocations(image: &mut LinkImage, target: TargetFormat) -> Result<()> {
    if target != TargetFormat::Elf {
        return Ok(());
    }
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    for input in &image.inputs {
        for section in &input.sections {
            if !image
                .piece_by_section
                .contains_key(&(section.object, section.index.0))
            {
                continue;
            }
            for reloc in &section.relocs {
                if reloc.kind != RelocationKind::GotRelative {
                    continue;
                }
                let key = match reloc.target {
                    RelocationTarget::Symbol(symbol) => TargetKey::Symbol(section.object, symbol.0),
                    RelocationTarget::Section(section_id) => {
                        TargetKey::Section(section.object, section_id.0)
                    }
                    RelocationTarget::Absolute => TargetKey::Absolute,
                    _ => return Err(Error::new("unsupported GOT relocation target")),
                };
                if seen.insert(key.clone()) {
                    keys.push(key);
                }
            }
        }
    }
    for key in keys {
        let data = image.groups.get_mut(&GroupKey::Data).expect("data group");
        let offset = data.reserve(8, 8)?;
        image.got.insert(key, offset);
    }
    Ok(())
}

fn input_symbol(
    image: &LinkImage,
    object: usize,
    raw_index: usize,
) -> Result<(usize, &InputSymbol)> {
    let input = image
        .inputs
        .get(object)
        .ok_or_else(|| Error::new("internal invalid object index"))?;
    let position = input
        .symbol_pos
        .get(&raw_index)
        .copied()
        .ok_or_else(|| Error::new("internal invalid symbol index"))?;
    Ok((position, &input.symbols[position]))
}

fn resolve_section(image: &LinkImage, object: usize, raw_section: usize) -> Result<u64> {
    let piece_index = image
        .piece_by_section
        .get(&(object, raw_section))
        .copied()
        .ok_or_else(|| Error::new("relocation target section was not linked"))?;
    let piece = &image.pieces[piece_index];
    let base = image
        .addresses
        .get(&piece.group)
        .copied()
        .ok_or_else(|| Error::new("internal missing output section address"))?;
    Ok(base + piece.offset)
}

fn resolve_defined_symbol(image: &LinkImage, object: usize, symbol: &InputSymbol) -> Result<u64> {
    let section = symbol
        .section
        .ok_or_else(|| Error::new(format!("unsupported absolute symbol {}", symbol.name)))?;
    Ok(resolve_section(image, object, section.0)? + symbol.value)
}

fn import_address(image: &LinkImage, name: &str) -> Option<u64> {
    let plain = name.strip_prefix("__imp_").unwrap_or(name);
    let index = image.import_by_name.get(plain).copied()?;
    let import = &image.imports[index];
    if name.starts_with("__imp_") {
        Some(image.addresses[&GroupKey::Rodata] + import.iat_offset)
    } else {
        Some(image.addresses[&GroupKey::Text] + import.stub_offset)
    }
}

fn resolve_symbol(image: &LinkImage, object: usize, raw_index: usize) -> Result<u64> {
    let (_, symbol) = input_symbol(image, object, raw_index)?;
    if symbol.undefined {
        if let Some((defined_object, defined_position)) = image.globals.get(&symbol.name).copied() {
            let defined = &image.inputs[defined_object].symbols[defined_position];
            return resolve_defined_symbol(image, defined_object, defined);
        }
        return import_address(image, &symbol.name)
            .ok_or_else(|| Error::new(format!("unresolved extern C symbol {}", symbol.name)));
    }
    resolve_defined_symbol(image, object, symbol)
}

fn resolve_symbol_name(image: &LinkImage, name: &str) -> Result<u64> {
    let (object, position) = image
        .globals
        .get(name)
        .copied()
        .ok_or_else(|| Error::new(format!("runtime entry symbol {name} is missing")))?;
    resolve_defined_symbol(image, object, &image.inputs[object].symbols[position])
}

fn target_key(reloc: &Reloc, object: usize) -> Result<TargetKey> {
    Ok(match reloc.target {
        RelocationTarget::Symbol(symbol) => TargetKey::Symbol(object, symbol.0),
        RelocationTarget::Section(section) => TargetKey::Section(object, section.0),
        RelocationTarget::Absolute => TargetKey::Absolute,
        _ => return Err(Error::new("unsupported relocation target")),
    })
}

fn resolve_key(image: &LinkImage, key: &TargetKey) -> Result<u64> {
    match *key {
        TargetKey::Symbol(object, symbol) => resolve_symbol(image, object, symbol),
        TargetKey::Section(object, section) => resolve_section(image, object, section),
        TargetKey::Absolute => Ok(0),
    }
}

fn apply_relocations(image: &mut LinkImage) -> Result<()> {
    let mut jobs = Vec::new();
    for input in &image.inputs {
        for section in &input.sections {
            let Some(piece_index) = image
                .piece_by_section
                .get(&(section.object, section.index.0))
                .copied()
            else {
                continue;
            };
            let section_len = section.mem_size.max(section.data.len() as u64);
            for reloc in &section.relocs {
                jobs.push((piece_index, section_len, reloc.clone()));
            }
        }
    }

    for (piece_index, section_len, reloc) in jobs {
        let piece = image.pieces[piece_index].clone();
        if reloc.kind == RelocationKind::None {
            continue;
        }
        let width = u64::from(reloc.size / 8);
        if width == 0 || reloc.size % 8 != 0 {
            return Err(Error::new("relocation outside input section"));
        }
        let end = reloc
            .offset
            .checked_add(width)
            .ok_or_else(|| Error::new("relocation offset overflow"))?;
        if end > section_len {
            return Err(Error::new("relocation outside input section"));
        }
        if !matches!(
            reloc.kind,
            RelocationKind::Absolute
                | RelocationKind::Relative
                | RelocationKind::PltRelative
                | RelocationKind::GotRelative
                | RelocationKind::ImageOffset
        ) {
            return Err(Error::new(format!(
                "unsupported relocation kind {:?}",
                reloc.kind
            )));
        }
        let key = target_key(&reloc, piece.object)?;
        let mut target = if key == TargetKey::Absolute {
            0
        } else {
            resolve_key(image, &key)?
        };
        if let Some(subtractor) = reloc.subtractor {
            target = target.wrapping_sub(resolve_symbol(image, piece.object, subtractor.0)?);
        }
        let group_base = image.addresses[&piece.group];
        let place_section_offset = piece
            .offset
            .checked_add(reloc.offset)
            .ok_or_else(|| Error::new("relocation offset overflow"))?;
        let place = group_base
            .checked_add(place_section_offset)
            .ok_or_else(|| Error::new("relocation offset overflow"))?;
        let implicit = if reloc.implicit_addend {
            read_sign_extended(
                &image.groups[&piece.group].data,
                place_section_offset,
                reloc.size,
            )?
        } else {
            0
        };
        let addend = reloc.addend as i128 + implicit as i128;
        let target = target as i128;
        let value = match reloc.kind {
            RelocationKind::Absolute => target + addend,
            RelocationKind::Relative | RelocationKind::PltRelative => {
                target + addend - place as i128
            }
            RelocationKind::GotRelative => {
                let got_offset = *image
                    .got
                    .get(&key)
                    .ok_or_else(|| Error::new("internal missing GOT entry"))?;
                image.got_values.insert(key.clone(), target as u64);
                let got_place = image.addresses[&GroupKey::Data] + got_offset;
                got_place as i128 + addend - place as i128
            }
            RelocationKind::ImageOffset => target + addend - image.image_base as i128,
            _ => unreachable!(),
        };
        let signed = reloc.encoding == RelocationEncoding::X86Signed
            || matches!(
                reloc.kind,
                RelocationKind::Relative
                    | RelocationKind::PltRelative
                    | RelocationKind::GotRelative
            );
        if !fits(value, reloc.size, signed) {
            return Err(Error::new(format!(
                "relocation overflow for {:?} relocation",
                reloc.kind
            )));
        }
        if reloc.size % 8 != 0 || reloc.size > 64 {
            return Err(Error::new("unsupported relocation size"));
        }
        let group = image.groups.get_mut(&piece.group).expect("output group");
        patch_bytes(
            &mut group.data,
            place_section_offset,
            value as u64,
            usize::from(reloc.size / 8),
        )?;
    }

    for (key, slot_value) in image.got_values.clone() {
        if let Some(slot_offset) = image.got.get(&key).copied() {
            let data = image.groups.get_mut(&GroupKey::Data).expect("data group");
            patch_bytes(&mut data.data, slot_offset, slot_value, 8)?;
        }
    }
    Ok(())
}

fn layout_elf(image: &mut LinkImage) -> Result<()> {
    let mut memory_offset = PAGE;
    for key in [GroupKey::Text, GroupKey::Rodata, GroupKey::Data] {
        memory_offset = align_to(memory_offset, PAGE)?;
        let address = ELF_BASE
            .checked_add(memory_offset)
            .ok_or_else(|| Error::new("section layout overflow"))?;
        image.addresses.insert(key.clone(), address);
        memory_offset = memory_offset
            .checked_add(image.groups[&key].data.len() as u64)
            .ok_or_else(|| Error::new("section layout overflow"))?;
    }
    let bss = GroupKey::Bss;
    let bss_end = ELF_BASE
        .checked_add(memory_offset)
        .ok_or_else(|| Error::new("section layout overflow"))?;
    let bss_addr = align_to(bss_end, image.groups[&bss].align.max(16))?;
    image.addresses.insert(bss.clone(), bss_addr);
    for key in image.groups.keys().cloned().collect::<Vec<_>>() {
        if matches!(key, GroupKey::Debug(_)) {
            image.addresses.insert(key, 0);
        }
    }
    Ok(())
}

#[derive(Clone)]
struct ElfSection {
    name: String,
    ty: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    align: u64,
    data: Vec<u8>,
    nobits: bool,
}

fn serialize_elf(image: &mut LinkImage) -> Result<Vec<u8>> {
    layout_elf(image)?;
    apply_relocations(image)?;

    let mut sections = vec![ElfSection {
        name: String::new(),
        ty: 0,
        flags: 0,
        addr: 0,
        offset: 0,
        size: 0,
        align: 0,
        data: Vec::new(),
        nobits: false,
    }];
    let mut cursor = PAGE;
    let fixed = [
        (GroupKey::Text, ".text", 1u32, 2u64 | 4),
        (GroupKey::Rodata, ".rodata", 1, 2),
        (GroupKey::Data, ".data", 1, 2 | 1),
    ];
    for (key, name, ty, flags) in fixed {
        cursor = align_to(cursor, PAGE)?;
        let group = &image.groups[&key];
        sections.push(ElfSection {
            name: name.into(),
            ty,
            flags,
            addr: image.addresses[&key],
            offset: cursor,
            size: group.data.len() as u64,
            align: group.align.max(16),
            data: group.data.clone(),
            nobits: false,
        });
        cursor += group.data.len() as u64;
    }
    let bss = &image.groups[&GroupKey::Bss];
    sections.push(ElfSection {
        name: ".bss".into(),
        ty: 8,
        flags: 2 | 1,
        addr: image.addresses[&GroupKey::Bss],
        offset: cursor,
        size: bss.data.len() as u64,
        align: bss.align.max(16),
        data: Vec::new(),
        nobits: true,
    });

    let mut debug_names = Vec::new();
    for key in image.groups.keys() {
        if let GroupKey::Debug(name) = key {
            debug_names.push(name.clone());
        }
    }
    debug_names.sort();
    for name in debug_names {
        let key = GroupKey::Debug(name.clone());
        let group = &image.groups[&key];
        sections.push(ElfSection {
            name: name.clone(),
            ty: 1,
            flags: 0,
            addr: 0,
            offset: cursor,
            size: group.data.len() as u64,
            align: 1,
            data: group.data.clone(),
            nobits: false,
        });
        cursor += group.data.len() as u64;
    }

    let mut output_group_index = HashMap::new();
    for (index, section) in sections.iter().enumerate() {
        match section.name.as_str() {
            ".text" => output_group_index.insert(GroupKey::Text, index),
            ".rodata" => output_group_index.insert(GroupKey::Rodata, index),
            ".data" => output_group_index.insert(GroupKey::Data, index),
            ".bss" => output_group_index.insert(GroupKey::Bss, index),
            _ => continue,
        };
    }

    // Symbol table. Local symbols precede global symbols as required by ELF.
    struct OutSymbol {
        name: String,
        value: u64,
        size: u64,
        info: u8,
        shndx: u16,
        global: bool,
    }
    let mut output_symbols = Vec::new();
    for (object, input) in image.inputs.iter().enumerate() {
        for symbol in &input.symbols {
            if symbol.undefined
                || symbol.name.is_empty()
                || symbol.section.is_none()
                || matches!(symbol.kind, SymbolKind::File | SymbolKind::Section)
            {
                continue;
            }
            let Some(section) = symbol.section else {
                continue;
            };
            let Some(piece_index) = image.piece_by_section.get(&(object, section.0)).copied()
            else {
                continue;
            };
            let group = &image.pieces[piece_index].group;
            let Some(shndx) = output_group_index.get(group).copied() else {
                continue;
            };
            let Ok(value) = resolve_defined_symbol(image, object, symbol) else {
                continue;
            };
            let typ = match symbol.kind {
                SymbolKind::Text => 2,
                SymbolKind::Data => 1,
                _ => 0,
            };
            let bind = if symbol.weak {
                2
            } else if symbol.global {
                1
            } else {
                0
            };
            output_symbols.push(OutSymbol {
                name: symbol.name.clone(),
                value,
                size: symbol.size,
                info: (bind << 4) | typ,
                shndx: shndx as u16,
                global: symbol.global || symbol.weak,
            });
        }
    }
    output_symbols.sort_by_key(|symbol| symbol.global);
    let first_global = output_symbols
        .iter()
        .position(|symbol| symbol.global)
        .unwrap_or(output_symbols.len()) as u32
        + 1;

    let mut symtab = vec![0; 24];
    let mut strtab = vec![0];
    for symbol in &output_symbols {
        let name_offset = strtab.len() as u32;
        strtab.extend_from_slice(symbol.name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&name_offset.to_le_bytes());
        symtab.push(symbol.info);
        symtab.push(0);
        symtab.extend_from_slice(&symbol.shndx.to_le_bytes());
        symtab.extend_from_slice(&symbol.value.to_le_bytes());
        symtab.extend_from_slice(&symbol.size.to_le_bytes());
    }

    cursor = align_to(cursor, 8)?;
    let symtab_offset = cursor;
    cursor += symtab.len() as u64;
    let strtab_offset = cursor;
    cursor += strtab.len() as u64;

    let symtab_index = sections.len();
    sections.push(ElfSection {
        name: ".symtab".into(),
        ty: 2,
        flags: 0,
        addr: 0,
        offset: symtab_offset,
        size: symtab.len() as u64,
        align: 8,
        data: symtab,
        nobits: false,
    });
    let strtab_index = sections.len();
    sections.push(ElfSection {
        name: ".strtab".into(),
        ty: 3,
        flags: 0,
        addr: 0,
        offset: strtab_offset,
        size: strtab.len() as u64,
        align: 1,
        data: strtab,
        nobits: false,
    });
    let shstrtab_index = sections.len();
    // Reserve the section now; its bytes are built after all names are known.
    sections.push(ElfSection {
        name: ".shstrtab".into(),
        ty: 3,
        flags: 0,
        addr: 0,
        offset: 0,
        size: 0,
        align: 1,
        data: Vec::new(),
        nobits: false,
    });

    let mut shstrtab = vec![0];
    let mut name_offsets = Vec::new();
    for section in &sections {
        name_offsets.push(shstrtab.len() as u32);
        shstrtab.extend_from_slice(section.name.as_bytes());
        shstrtab.push(0);
    }
    let shstrtab_offset = cursor;
    cursor += shstrtab.len() as u64;
    sections[shstrtab_index].offset = shstrtab_offset;
    sections[shstrtab_index].size = shstrtab.len() as u64;
    sections[shstrtab_index].data = shstrtab;
    let section_header_offset = align_to(cursor, 8)?;

    let entry = resolve_symbol_name(image, "sangc_v2_start")?;
    let mut output = vec![0; 64];
    output[0..4].copy_from_slice(b"\x7fELF");
    output[4] = 2;
    output[5] = 1;
    output[6] = 1;
    output[16..18].copy_from_slice(&2u16.to_le_bytes());
    output[18..20].copy_from_slice(&62u16.to_le_bytes());
    output[20..24].copy_from_slice(&1u32.to_le_bytes());
    output[24..32].copy_from_slice(&entry.to_le_bytes());
    output[32..40].copy_from_slice(&64u64.to_le_bytes());
    output[40..48].copy_from_slice(&section_header_offset.to_le_bytes());
    output[52..54].copy_from_slice(&64u16.to_le_bytes());
    output[54..56].copy_from_slice(&56u16.to_le_bytes());
    output[56..58].copy_from_slice(&4u16.to_le_bytes());
    output[58..60].copy_from_slice(&64u16.to_le_bytes());
    let section_count = u16::try_from(sections.len())
        .map_err(|_| Error::new("too many ELF sections"))?;
    let shstrtab_index = u16::try_from(shstrtab_index)
        .map_err(|_| Error::new("ELF section header string table index overflow"))?;
    output[60..62].copy_from_slice(&section_count.to_le_bytes());
    output[62..64].copy_from_slice(&shstrtab_index.to_le_bytes());

    resize_vec(&mut output, 64 + 4 * 56);
    let write_ph = |output: &mut Vec<u8>,
                    index: usize,
                    offset: u64,
                    vaddr: u64,
                    filesz: u64,
                    memsz: u64,
                    flags: u32| {
        let at = 64 + index * 56;
        output[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        output[at + 4..at + 8].copy_from_slice(&flags.to_le_bytes());
        output[at + 8..at + 16].copy_from_slice(&offset.to_le_bytes());
        output[at + 16..at + 24].copy_from_slice(&vaddr.to_le_bytes());
        output[at + 24..at + 32].copy_from_slice(&vaddr.to_le_bytes());
        output[at + 32..at + 40].copy_from_slice(&filesz.to_le_bytes());
        output[at + 40..at + 48].copy_from_slice(&memsz.to_le_bytes());
        output[at + 48..at + 56].copy_from_slice(&PAGE.to_le_bytes());
    };
    let text = &sections[1];
    write_ph(
        &mut output,
        0,
        0,
        ELF_BASE,
        text.offset + text.size,
        text.offset + text.size,
        4 | 1,
    );
    let rodata = &sections[2];
    write_ph(
        &mut output,
        1,
        rodata.offset,
        rodata.addr,
        rodata.size,
        rodata.size,
        4,
    );
    let data = &sections[3];
    let bss = &sections[4];
    let rw_mem_size = if bss.size == 0 {
        data.size
    } else {
        bss.addr + bss.size - data.addr
    };
    write_ph(
        &mut output,
        2,
        data.offset,
        data.addr,
        data.size,
        rw_mem_size,
        4 | 2,
    );
    let gnu_stack = 64 + 3 * 56;
    output[gnu_stack..gnu_stack + 4].copy_from_slice(&0x6474_e551u32.to_le_bytes());
    output[gnu_stack + 4..gnu_stack + 8].copy_from_slice(&(4u32 | 2).to_le_bytes());
    output[gnu_stack + 48..gnu_stack + 56].copy_from_slice(&16u64.to_le_bytes());

    for section in &sections {
        if section.nobits || section.data.is_empty() {
            continue;
        }
        write_at(&mut output, section.offset, &section.data);
    }

    resize_vec(
        &mut output,
        section_header_offset as usize + sections.len() * 64,
    );
    for (index, section) in sections.iter().enumerate() {
        let at = section_header_offset as usize + index * 64;
        output[at..at + 4].copy_from_slice(&name_offsets[index].to_le_bytes());
        output[at + 4..at + 8].copy_from_slice(&section.ty.to_le_bytes());
        output[at + 8..at + 16].copy_from_slice(&section.flags.to_le_bytes());
        output[at + 16..at + 24].copy_from_slice(&section.addr.to_le_bytes());
        output[at + 24..at + 32].copy_from_slice(&section.offset.to_le_bytes());
        output[at + 32..at + 40].copy_from_slice(&section.size.to_le_bytes());
        if index == symtab_index {
            output[at + 40..at + 44].copy_from_slice(&(strtab_index as u32).to_le_bytes());
            output[at + 44..at + 48].copy_from_slice(&first_global.to_le_bytes());
            output[at + 56..at + 64].copy_from_slice(&24u64.to_le_bytes());
        }
        output[at + 48..at + 56].copy_from_slice(&section.align.to_le_bytes());
    }
    Ok(output)
}

#[derive(Clone)]
struct PeSection {
    group: GroupKey,
    name: &'static str,
    characteristics: u32,
    rva: u64,
    raw_offset: u64,
    virtual_size: u64,
    raw_size: u64,
}

fn layout_pe(image: &mut LinkImage) -> Result<(Vec<PeSection>, u64, u64)> {
    let mut ordered = Vec::new();
    for (group, name, characteristics) in [
        (GroupKey::Text, ".text", 0x6000_0020u32),
        (GroupKey::Rodata, ".rdata", 0x4000_0040u32),
        (GroupKey::Data, ".data", 0xc000_0040u32),
        (GroupKey::Bss, ".bss", 0xc000_0080u32),
    ] {
        let size = image.groups[&group].data.len() as u64;
        if size != 0 || matches!(group, GroupKey::Text | GroupKey::Rodata) {
            ordered.push((group, name, characteristics, size));
        }
    }
    let headers_size = align_to(
        0x80 + 4 + 20 + 240 + ordered.len() as u64 * 40,
        PE_FILE_ALIGN,
    )?;
    let mut raw_cursor = headers_size;
    let mut rva_cursor = PAGE;
    let mut sections = Vec::new();
    for (group, name, characteristics, size) in ordered {
        let raw_size = if group == GroupKey::Bss {
            0
        } else {
            align_to(size, PE_FILE_ALIGN)?
        };
        image
            .addresses
            .insert(group.clone(), PE_IMAGE_BASE + rva_cursor);
        sections.push(PeSection {
            group,
            name,
            characteristics,
            rva: rva_cursor,
            raw_offset: raw_cursor,
            virtual_size: size,
            raw_size,
        });
        raw_cursor = raw_cursor
            .checked_add(raw_size)
            .ok_or_else(|| Error::new("section layout overflow"))?;
        rva_cursor = rva_cursor
            .checked_add(align_to(size.max(1), PAGE)?)
            .ok_or_else(|| Error::new("section layout overflow"))?;
    }
    Ok((sections, headers_size, rva_cursor))
}

fn patch_pe_imports(image: &mut LinkImage) -> Result<()> {
    let Some(layout) = image.import_layout else {
        return Ok(());
    };
    let rdata_rva = image.addresses[&GroupKey::Rodata] - PE_IMAGE_BASE;
    let text_rva = image.addresses[&GroupKey::Text] - PE_IMAGE_BASE;
    let imports = image.imports.clone();
    {
        let rdata = image
            .groups
            .get_mut(&GroupKey::Rodata)
            .expect("rdata group");
        let descriptor = layout.descriptor as usize;
        rdata.data[descriptor..descriptor + 4]
            .copy_from_slice(&((rdata_rva + layout.ilt_base) as u32).to_le_bytes());
        rdata.data[descriptor + 12..descriptor + 16]
            .copy_from_slice(&((rdata_rva + layout.dll_name) as u32).to_le_bytes());
        rdata.data[descriptor + 16..descriptor + 20]
            .copy_from_slice(&((rdata_rva + layout.iat_base) as u32).to_le_bytes());
        for import in &imports {
            let hint_rva = rdata_rva + import.hint_offset;
            patch_bytes(&mut rdata.data, import.ilt_offset, hint_rva, 8)?;
            patch_bytes(&mut rdata.data, import.iat_offset, hint_rva, 8)?;
        }
    }
    for import in &imports {
        let iat_absolute = image.addresses[&GroupKey::Rodata] + import.iat_offset;
        let stub_absolute = PE_IMAGE_BASE + text_rva + import.stub_offset;
        let displacement = iat_absolute as i64 - (stub_absolute as i64 + 6);
        if !fits(displacement as i128, 32, true) {
            return Err(Error::new("import thunk relocation overflow"));
        }
        let text = image.groups.get_mut(&GroupKey::Text).expect("text group");
        let patch_offset = import
            .stub_offset
            .checked_add(2)
            .ok_or_else(|| Error::new("relocation offset overflow"))?;
        patch_bytes(&mut text.data, patch_offset, displacement as u64, 4)?;
    }
    Ok(())
}

fn serialize_pe(image: &mut LinkImage) -> Result<Vec<u8>> {
    let (sections, headers_size, size_of_image) = layout_pe(image)?;
    apply_relocations(image)?;
    patch_pe_imports(image)?;
    let entry = resolve_symbol_name(image, "sangc_v2_start")? - PE_IMAGE_BASE;

    let mut output = vec![0; headers_size as usize];
    output[0..2].copy_from_slice(b"MZ");
    output[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    output[0x80..0x84].copy_from_slice(b"PE\0\0");
    let coff = 0x84;
    output[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
    let pe_section_count = u16::try_from(sections.len())
        .map_err(|_| Error::new("too many PE sections"))?;
    output[coff + 2..coff + 4].copy_from_slice(&pe_section_count.to_le_bytes());
    output[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
    output[coff + 18..coff + 20].copy_from_slice(&0x0023u16.to_le_bytes());

    let opt = coff + 20;
    output[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
    let text = sections
        .iter()
        .find(|section| section.group == GroupKey::Text)
        .expect("text section");
    let size_of_code = text.raw_size;
    let size_of_initialized = sections
        .iter()
        .filter(|section| matches!(section.group, GroupKey::Rodata | GroupKey::Data))
        .map(|section| section.raw_size)
        .sum::<u64>();
    let size_of_uninitialized = sections
        .iter()
        .filter(|section| section.group == GroupKey::Bss)
        .map(|section| section.virtual_size)
        .sum::<u64>();
    output[opt + 4..opt + 8].copy_from_slice(&(size_of_code as u32).to_le_bytes());
    output[opt + 8..opt + 12].copy_from_slice(&(size_of_initialized as u32).to_le_bytes());
    output[opt + 12..opt + 16].copy_from_slice(&(size_of_uninitialized as u32).to_le_bytes());
    output[opt + 16..opt + 20].copy_from_slice(&(entry as u32).to_le_bytes());
    output[opt + 20..opt + 24].copy_from_slice(&(text.rva as u32).to_le_bytes());
    output[opt + 24..opt + 32].copy_from_slice(&PE_IMAGE_BASE.to_le_bytes());
    output[opt + 32..opt + 36].copy_from_slice(&(PAGE as u32).to_le_bytes());
    output[opt + 36..opt + 40].copy_from_slice(&(PE_FILE_ALIGN as u32).to_le_bytes());
    output[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes());
    output[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes());
    output[opt + 56..opt + 60].copy_from_slice(&(size_of_image as u32).to_le_bytes());
    output[opt + 60..opt + 64].copy_from_slice(&(headers_size as u32).to_le_bytes());
    output[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    output[opt + 70..opt + 72].copy_from_slice(&0x0100u16.to_le_bytes());
    output[opt + 72..opt + 80].copy_from_slice(&(8 * 1024 * 1024u64).to_le_bytes());
    output[opt + 80..opt + 88].copy_from_slice(&(64 * 1024u64).to_le_bytes());
    output[opt + 88..opt + 96].copy_from_slice(&(1024 * 1024u64).to_le_bytes());
    output[opt + 96..opt + 104].copy_from_slice(&4096u64.to_le_bytes());
    output[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    if let Some(layout) = image.import_layout {
        let rdata = sections
            .iter()
            .find(|section| section.group == GroupKey::Rodata)
            .expect("rdata section");
        output[opt + 112 + 8..opt + 112 + 12]
            .copy_from_slice(&((rdata.rva + layout.descriptor) as u32).to_le_bytes());
        output[opt + 112 + 12..opt + 112 + 16].copy_from_slice(&40u32.to_le_bytes());
    }

    let mut section_header = opt + 240;
    for section in &sections {
        let mut encoded_name = [0u8; 8];
        encoded_name[..section.name.len()].copy_from_slice(section.name.as_bytes());
        output[section_header..section_header + 8].copy_from_slice(&encoded_name);
        output[section_header + 8..section_header + 12]
            .copy_from_slice(&(section.virtual_size as u32).to_le_bytes());
        output[section_header + 12..section_header + 16]
            .copy_from_slice(&(section.rva as u32).to_le_bytes());
        output[section_header + 16..section_header + 20]
            .copy_from_slice(&(section.raw_size as u32).to_le_bytes());
        output[section_header + 20..section_header + 24]
            .copy_from_slice(&(section.raw_offset as u32).to_le_bytes());
        output[section_header + 36..section_header + 40]
            .copy_from_slice(&section.characteristics.to_le_bytes());
        section_header += 40;
        if section.group != GroupKey::Bss {
            let data = image.groups[&section.group].data.clone();
            write_at(&mut output, section.raw_offset, &data);
        }
    }
    let end = sections
        .iter()
        .map(|section| section.raw_offset + section.raw_size)
        .max()
        .unwrap_or(headers_size);
    resize_vec(&mut output, end as usize);
    Ok(output)
}

/// Link one program object plus the runtime objects into a final executable.
pub fn link(program: &[u8], runtimes: &[&[u8]], target: TargetFormat) -> Result<Vec<u8>> {
    let mut image = prepare_image(program, runtimes, target)?;
    match target {
        TargetFormat::Elf => serialize_elf(&mut image),
        TargetFormat::Pe => serialize_pe(&mut image),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_reloc(offset: u64, size: u8, target: RelocationTarget, addend: i64) -> Reloc {
        Reloc {
            offset,
            kind: RelocationKind::Absolute,
            encoding: RelocationEncoding::Generic,
            size,
            target,
            subtractor: None,
            addend,
            implicit_addend: false,
        }
    }

    fn relocation_image(
        section_len: usize,
        piece_offset: u64,
        reloc: Reloc,
        group_base: u64,
    ) -> LinkImage {
        let piece_start = piece_offset as usize;
        let mut group_data = vec![0; piece_start + section_len];
        group_data[piece_start..piece_start + section_len].fill(0);

        let section_index = SectionIndex(0);
        let input = InputImage {
            format: BinaryFormat::Elf,
            sections: vec![InputSection {
                object: 0,
                index: section_index,
                name: ".text".into(),
                data: vec![0; section_len],
                mem_size: section_len as u64,
                align: 1,
                kind: SectionKind::Text,
                relocs: vec![reloc],
            }],
            symbols: Vec::new(),
            symbol_pos: HashMap::new(),
        };
        let mut groups = BTreeMap::new();
        groups.insert(
            GroupKey::Text,
            Group {
                data: group_data,
                align: 1,
            },
        );
        groups.insert(GroupKey::Data, Group::new());
        let mut piece_by_section = HashMap::new();
        piece_by_section.insert((0, section_index.0), 0);
        let mut addresses = BTreeMap::new();
        addresses.insert(GroupKey::Text, group_base);
        LinkImage {
            inputs: vec![input],
            groups,
            pieces: vec![Piece {
                object: 0,
                group: GroupKey::Text,
                offset: piece_offset,
            }],
            piece_by_section,
            globals: HashMap::new(),
            got: HashMap::new(),
            got_values: HashMap::new(),
            imports: Vec::new(),
            import_by_name: HashMap::new(),
            import_layout: None,
            addresses,
            image_base: ELF_BASE,
        }
    }

    #[test]
    fn alignment_rejects_non_power_of_two_and_overflow() {
        assert_eq!(align_to(0, 1).unwrap(), 0);
        assert_eq!(align_to(4097, 4096).unwrap(), 8192);
        for align in [0, 3, 6, 4095, u64::MAX] {
            assert!(align_to(0, align).is_err(), "align={align}");
        }
        assert!(align_to(u64::MAX, 2).is_err());

        let mut group = Group::new();
        assert!(group.reserve(1, 3).is_err());
        group.data.resize(1, 0);
        assert!(group.reserve(u64::MAX, 1).is_err());
    }

    #[test]
    fn relocation_width_edges_match_exact_ranges() {
        for signed in [false, true] {
            for bits in [0, 65, u8::MAX] {
                assert!(!fits(0, bits, signed), "bits={bits} signed={signed}");
            }
        }

        assert!(fits(-1, 1, true));
        assert!(fits(0, 1, true));
        assert!(!fits(1, 1, true));
        assert!(fits(1, 1, false));
        assert!(!fits(2, 1, false));
        assert!(!fits(-1, 1, false));

        assert!(fits(i64::MIN as i128, 64, true));
        assert!(fits(i64::MAX as i128, 64, true));
        assert!(!fits((i64::MIN as i128) - 1, 64, true));
        assert!(!fits((i64::MAX as i128) + 1, 64, true));
        assert!(fits(u64::MAX as i128, 64, false));
        assert!(!fits((u64::MAX as i128) + 1, 64, false));
        assert!(!fits(-1, 64, false));
    }

    #[test]
    fn unsigned_absolute_relocation_accepts_u64_max() {
        let reloc = test_reloc(0, 64, RelocationTarget::Section(SectionIndex(0)), 0);
        let mut image = relocation_image(8, 0, reloc, u64::MAX);
        apply_relocations(&mut image).unwrap();
        assert_eq!(
            image.groups[&GroupKey::Text].data[..8],
            u64::MAX.to_le_bytes()
        );
    }

    #[test]
    fn unsigned_absolute_relocation_rejects_negative_values() {
        let reloc = test_reloc(0, 64, RelocationTarget::Absolute, -1);
        let mut image = relocation_image(8, 0, reloc, ELF_BASE);
        let error = apply_relocations(&mut image).unwrap_err();
        assert!(error.message.contains("relocation overflow"));
    }

    #[test]
    fn relocation_offset_overflow_is_a_linker_error() {
        let reloc = test_reloc(u64::MAX, 64, RelocationTarget::Absolute, 0);
        let mut image = relocation_image(8, 1, reloc, ELF_BASE);
        let error = apply_relocations(&mut image).unwrap_err();
        assert_eq!(error.message, "relocation offset overflow");
    }

    #[test]
    fn relocation_patch_accepts_exact_end_and_rejects_past_end() {
        let reloc = test_reloc(0, 64, RelocationTarget::Absolute, 0);
        let mut image = relocation_image(8, 0, reloc, ELF_BASE);
        apply_relocations(&mut image).unwrap();

        let reloc = test_reloc(1, 64, RelocationTarget::Absolute, 0);
        let mut image = relocation_image(8, 0, reloc, ELF_BASE);
        let error = apply_relocations(&mut image).unwrap_err();
        assert_eq!(error.message, "relocation outside input section");
    }

    #[test]
    fn relocation_cannot_escape_into_adjacent_group_bytes() {
        let reloc = test_reloc(8, 64, RelocationTarget::Absolute, 0);
        let mut image = relocation_image(8, 0, reloc, ELF_BASE);
        image.groups.get_mut(&GroupKey::Text).unwrap().data.resize(32, 0);
        let error = apply_relocations(&mut image).unwrap_err();
        assert_eq!(error.message, "relocation outside input section");
    }
}
