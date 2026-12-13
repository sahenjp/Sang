pub mod ast;
pub mod codegen;
pub mod lexer;
pub mod parser;
mod specialize;
pub mod typecheck;
pub mod v2;
pub type Res<T> = Result<T, String>;
pub fn check(src: &str) -> Res<Vec<ast::Function>> {
    let mut p = parser::parse(lexer::lex(src)?)?;
    typecheck::check(&mut p)?;
    Ok(p)
}
