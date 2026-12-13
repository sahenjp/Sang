#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Int,
    Float,
    Bool,
    Str,
    Unit,
    Ints,
    Floats,
    Option,
    Result,
}
impl Ty {
    pub fn element(self) -> Option<Self> {
        match self {
            Self::Ints => Some(Self::Int),
            Self::Floats => Some(Self::Float),
            _ => None,
        }
    }
}
#[derive(Debug)]
pub struct Function {
    pub name: String,
    pub args: Vec<(String, Ty)>,
    pub ret: Ty,
    pub io: bool,
    pub body: Block,
}
pub type Block = Vec<(usize, Stmt)>;
#[derive(Debug)]
pub enum Stmt {
    Bind(bool, String, Expr),
    Set(Expr, Expr),
    Return(Expr),
    Eval(Expr),
    If(Expr, Block, Block),
    For(String, Expr, Expr, Block),
    While(Expr, Block),
}
#[derive(Debug)]
pub struct Expr {
    pub kind: Kind,
    pub ty: Ty,
}
#[derive(Debug)]
pub enum Kind {
    Lit(String, Ty),
    Var(String),
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
}
impl Kind {
    pub fn expr(self) -> Expr {
        Expr {
            kind: self,
            ty: Ty::Unit,
        }
    }
}
