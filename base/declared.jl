# This file is a part of Julia. License is MIT: https://julialang.org/license

# Base's declared signatures (traits §6.5, §10.4; compiler §6.8; the design of fully typed packages, rules 21 and 22).
# A declaration is read only by fully typed code, at a call whose argument types leave it unsettled (a value known by
# its set, an opaque stand-in): such a call has the declared result, checked where it returns. Plain code reads none:
# its inference, its results and what ends its code are as without them. Base's own methods are defined while no
# definition hook runs; a gate checks each against the declarations (`base_declared`, the library's `check_declared`).
# Loaded late in Base's build, as `iotrait.jl` is: every function it declares is defined, and the system image keeps
# the entries with the functions' TypeNames.

# Two sets of Base's own, whose contracts are the declared signatures that name them (traits §10.4): `==` is
# two-valued at two `Equatable`s and lifted elsewhere. A set is open from its declaration, before its binding is
# published (compiler §4.1); its members join by Base's memberships below, a package's type by its owner's
# (`@implement Equatable T`), checked against the declarations that name the set.
Core.declare_global(Base, :Equatable, false)
Core.declare_global(Base, :BoolLike, false)
Core.@latestworld
let t = Core._abstracttype(Base, :Equatable, Core.svec())
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, :Equatable, t)
end
let t = Core._abstracttype(Base, :BoolLike, Core.svec())
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, :BoolLike, t)
end
public Equatable, BoolLike
Core.@latestworld

"""
    Equatable

The values whose `==` is two-valued: `a == b` is a `Bool` where both `a` and `b` are members (traits §10.4). Base's
members: `Number`, `AbstractChar`, `AbstractString`, `Symbol`, `Nothing`. A package's type joins by its owner's
membership, checked against `==`'s declared signature at two members.
"""
Equatable

"""
    BoolLike

The results of a comparison that may be lifted: `Bool`, `Missing`, and a package's own (a symbolic expression). Its
operations are the lifted `!`, `&` and `|` (traits §10.4). `==` returns a `BoolLike` where its arguments are not both
`Equatable`.
"""
BoolLike

for T in (Number, AbstractChar, AbstractString, Symbol, Nothing)
    ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), T, Equatable, Base, nothing, :self)
end
for T in (Bool, Missing)
    ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), T, BoolLike, Base, nothing, :self)
end
Core.@latestworld

# `declare(f, sig, rt; vars, kw)`: the entry `svec(sig, rt, kw, Base, file, line)` on `f`'s TypeName (compiler §6.8),
# `sig` and `rt` in the variables `vars`, the signature wrapped in those it names. The runtime checks the entry's
# shape; the nesting of two entries and Base's own methods are checked by the gate.
function _declare_base(@nospecialize(f), @nospecialize(argtypes::Tuple), @nospecialize(rt), vars::Tuple, line::Int)
    sig = Tuple{typeof(f), argtypes...}
    for v in reverse(vars)
        sig = UnionAll(v::TypeVar, sig)
    end
    ccall(:jl_declare_signature, Cvoid, (Any, Any), f, Core.svec(sig, rt, nothing, Base, Symbol(@__FILE__), line))
    nothing
end

# Tier 1, printing and errors (the plan's §5.2): what every program's error path reaches. A declared `Nothing` is not
# used: the caller has `nothing`, whatever method runs (traits §6.5).
_declare_base(show,      (IO, Any),            Nothing, (), @__LINE__)
_declare_base(show,      (IO, MIME, Any),      Nothing, (), @__LINE__)
_declare_base(print,     (IO, Vararg{Any}),    Nothing, (), @__LINE__)
_declare_base(println,   (IO, Vararg{Any}),    Nothing, (), @__LINE__)
# any value is thrown, and a `catch` holds it typed `Any`: the declaration takes every value, an `Exception` or not
_declare_base(showerror, (IO, Any),            Nothing, (), @__LINE__)
_declare_base(repr,      (Any,),               String,  (), @__LINE__)
_declare_base(sprint,    (Any, Vararg{Any}),   String,  (), @__LINE__)

# Tier 2, comparing and hashing: what `Dict`, `Set`, `in`, `unique` and `sort!` call on an element. `==` has two
# declared signatures (the design's rule 22): `Bool` at two `Equatable`s, the short name, which code that branches
# needs; a `BoolLike` elsewhere. The narrower one's result lies within the wider one's.
_declare_base(isequal,   (Any, Any),           Bool,    (), @__LINE__)
_declare_base(isless,    (Any, Any),           Bool,    (), @__LINE__)
_declare_base(hash,      (Any,),               UInt,    (), @__LINE__)
_declare_base(hash,      (Any, UInt),          UInt,    (), @__LINE__)
_declare_base(==,        (Any, Any),           BoolLike, (), @__LINE__)
let A = TypeVar(:A, Equatable), B = TypeVar(:B, Equatable)
    _declare_base(==,    (A, B),               Bool,    (A, B), @__LINE__)
end
# `BoolLike`'s operations, the lifted logic
_declare_base(!,         (BoolLike,),          BoolLike, (), @__LINE__)
_declare_base(&,         (BoolLike, BoolLike), BoolLike, (), @__LINE__)
_declare_base(|,         (BoolLike, BoolLike), BoolLike, (), @__LINE__)

# Tier 3 (the plan's §5.2), without `convert` (open issue 274) and `string` (open: `string(s::AbstractString)` returns
# its argument). `length` is `HasTLength{L}`'s operation, its result the member's length type (BaseTraits).
_declare_base(ndims,       (Any,),             Int,     (), @__LINE__)
_declare_base(eltype,      (Any,),             Type,    (), @__LINE__)
_declare_base(displaysize, (IO,),              Tuple{Int, Int}, (), @__LINE__)
_declare_base(displaysize, (),                 Tuple{Int, Int}, (), @__LINE__)
