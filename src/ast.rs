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
    Param(usize),
    SliceParam(usize),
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
#[derive(Clone, Debug)]
pub struct Function {
    pub line: usize,
    pub params: Vec<String>,
    pub name: String,
    pub args: Vec<(String, Ty)>,
    pub ret: Ty,
    pub io: bool,
    pub body: Block,
}
pub type Block = Vec<(usize, Stmt)>;
#[derive(Clone, Debug)]
pub enum Stmt {
    Bind(bool, String, Expr),
    Set(Expr, Expr),
    Return(Expr),
    Eval(Expr),
    If(Expr, Block, Block),
    For(String, Expr, Expr, Block),
    While(Expr, Block),
}
#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: Kind,
    pub ty: Ty,
}
#[derive(Clone, Debug)]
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
