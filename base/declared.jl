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
members are its concrete types and closed families whose `==` returns a `Bool`: `Bool`, the fixed-width integers and
floats, `BigInt`, `BigFloat`, `Rational` and `Complex` of these, `Char`, `String`, `SubString{String}`, `Symbol`,
`Nothing`. An open abstract type is no member: `Number`, `Real`, `AbstractString` and `AbstractChar` promise nothing
about the types declared under them. A package's type joins by its owner's `@implement Base.Equatable T`, checked
against `==`'s declared signature at two members. A variable bounded by `Equatable` is checked at its box (traits §14.1).
"""
Equatable

"""
    BoolLike

The results of a comparison that may be lifted: `Bool`, `Missing`, and a package's own (a symbolic expression). Its
operations are the lifted `!`, `&` and `|` (traits §10.4). `==` returns a `BoolLike` where its arguments are not both
`Equatable`.
"""
BoolLike

# Base's concrete types and closed families whose `==` is a `Bool` (traits §10.4); never an open abstract type, whose
# membership would take every type anyone declares under it (a symbolic `Num <: Real` returns an expression)
let ints = Union{Bool, BitInteger, BigInt}, reals = Union{Bool, BitInteger, BigInt, IEEEFloat, BigFloat}
    R = let S = TypeVar(:S, ints); UnionAll(S, Rational{S}); end
    C = let S = TypeVar(:S, Union{reals, R}); UnionAll(S, Complex{S}); end
    for T in (uniontypes(ints)..., uniontypes(IEEEFloat)..., BigFloat, R, C,
              Char, String, SubString{String}, Symbol, Nothing)
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), T, Equatable, Base, nothing, :self)
    end
end
for T in (Bool, Missing)
    ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), T, BoolLike, Base, nothing, :self)
end
# `Equatable`'s kept forms (lowering §2), so that a variable bounded by it is checked at its box, as at any trait's
# (traits §14.1): `Dynamic{Z}` and `Compiled{Z}` where `Z <: Equatable` are members, forwarding by `object`
let Z = TypeVar(:Z, Equatable)
    for K in (Core.Dynamic, Core.Compiled)
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), UnionAll(Z, K{Z}), Equatable, Base, :object, :field)
    end
end
Core.@latestworld
# Base's equality family at a kept form of `Equatable` (lowering §2): `==` and `isequal` at two members, each kept form
# opened to its object at either argument and at both, and `hash`, so a box compares and hashes as the value it holds and
# `isequal(a, b)` implies `hash(a) == hash(b)`. Marked so that Julia makes no forwarder for them and the library reads
# them as the contract's own.
for f in (==, isequal), K in (Core.Dynamic, Core.Compiled)
    @eval function (::typeof($f))(a::$K{<:Equatable}, b::Equatable)
        $(Expr(:meta, :no_forwarder))
        $(Expr(:meta, :kept_forwarding))
        $f(getfield(a, :object), b)::Bool
    end
    @eval function (::typeof($f))(a::Equatable, b::$K{<:Equatable})
        $(Expr(:meta, :no_forwarder))
        $(Expr(:meta, :kept_forwarding))
        $f(a, getfield(b, :object))::Bool
    end
    for K2 in (Core.Dynamic, Core.Compiled)
        @eval function (::typeof($f))(a::$K{<:Equatable}, b::$K2{<:Equatable})
            $(Expr(:meta, :no_forwarder))
            $(Expr(:meta, :kept_forwarding))
            $f(getfield(a, :object), getfield(b, :object))::Bool
        end
    end
end
# (`isequal` and `hash` are declared functions, no operation of the set: each forwarder asserts its declared result, as a
# fully typed caller does, rule 22; `hash` of one argument too, which a type may define apart)
for K in (Core.Dynamic, Core.Compiled)
    @eval function hash(a::$K{<:Equatable}, h::UInt)
        $(Expr(:meta, :no_forwarder))
        $(Expr(:meta, :kept_forwarding))
        hash(getfield(a, :object), h)::UInt
    end
    @eval function hash(a::$K{<:Equatable})
        $(Expr(:meta, :no_forwarder))
        $(Expr(:meta, :kept_forwarding))
        hash(getfield(a, :object))::UInt
    end
end

# `declare(f, sig, rt; vars, kw)`: the entry `svec(sig, rt, kw, Base, file, line)` on `f`'s TypeName, a type's own for a
# constructor (compiler §6.8),
# `sig` and `rt` in the variables `vars`, the signature wrapped in those it names. The runtime checks the entry's
# shape; the nesting of two entries and Base's own methods are checked by the gate.
function _declare_base(@nospecialize(f), @nospecialize(argtypes::Tuple), @nospecialize(rt), vars::Tuple, line::Int)
    # (a type called as a constructor, `IteratorSize(T)`: its callee type is `Type{f}`, its entries on its own TypeName)
    sig = Tuple{f isa Type ? Type{f} : typeof(f), argtypes...}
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
# `Equatable`'s operation for the compiler (compiler §4.1), derived from the declared signature that names the set (its
# contract, traits §10.4), as the library reads the same entries for its membership's check: `==` at two members a `Bool`
# in every code, so a call at a box's object has its declared result, as `IntegerLike`'s operations do
let ops = Any[]
    for e in ccall(:jl_declared_signatures, Any, (Any,), ==)::Core.SimpleVector
        sig, rt = (e::Core.SimpleVector)[1], e[2]
        b = unwrap_unionall(sig)::DataType
        all(p -> p isa TypeVar && p.ub === Equatable, b.parameters[2:end]) || continue
        push!(ops, Core.svec(==, Tuple{typeof(==), Equatable, Equatable}, rt, nothing))
    end
    ccall(:jl_set_contract_operations, Cvoid, (Any, Any), Equatable, Core.svec(ops...))
end
# `BoolLike`'s operations, the lifted logic
_declare_base(!,         (BoolLike,),          BoolLike, (), @__LINE__)
_declare_base(&,         (BoolLike, BoolLike), BoolLike, (), @__LINE__)
_declare_base(|,         (BoolLike, BoolLike), BoolLike, (), @__LINE__)

# Tier 3 (the plan's §5.2), without `string` (open: `string(s::AbstractString)` returns its argument). `length` is
# `HasTLength{L}`'s operation, its result the member's length type (BaseTraits).
_declare_base(ndims,       (Any,),             Int,     (), @__LINE__)
_declare_base(eltype,      (Any,),             Type,    (), @__LINE__)
_declare_base(displaysize, (IO,),              Tuple{Int, Int}, (), @__LINE__)
_declare_base(displaysize, (),                 Tuple{Int, Int}, (), @__LINE__)

# The surface's first tier (traits §10.6). `convert`'s identity: a value already of the type converts to itself, Base's
# `convert(::Type{T}, x::T) where {T} = x` covers every type. Every other conversion is `ConvertsTo{T}`'s operation
# (below): a conversion with no method stays Julia's failure signal, which a declaration at every type would hide (open
# issue 274).
let T = TypeVar(:T)
    _declare_base(convert, (Type{T}, T),       T,       (T,), @__LINE__)
end
# Base's trait functions, each a small union of singletons (traits §10.6): a branch on one is a case analysis over its
# members. Each has a method at every type (`IteratorSize(::Type) = HasLength()`), so the declaration takes an unbounded
# variable (traits §6.5).
_declare_base(IteratorSize,   (Type,),         Union{HasLength, HasShape, IsInfinite, SizeUnknown}, (), @__LINE__)
_declare_base(IteratorEltype, (Type,),         Union{HasEltype, EltypeUnknown},                     (), @__LINE__)
_declare_base(IndexStyle,     (Type,),         Union{IndexLinear, IndexCartesian},                  (), @__LINE__)

# `IO`'s operations (compiler §7.5; traits §10.4), each at the result Base's streams return: an `Int` from `write` of a
# byte, a `UInt8` from `read` of one; `unsafe_write` counts in an `Int` or, at Core's streams and `Filesystem.File`, in
# a `UInt`; `unsafe_read` returns `nothing`. The same results are the contract's (`iotrait.jl`), which a call at a
# receiver typed `IO` splits by.
_declare_base(write,        (IO, UInt8),               Int,               (), @__LINE__)
_declare_base(read,         (IO, Type{UInt8}),         UInt8,             (), @__LINE__)
_declare_base(unsafe_write, (IO, Ptr{UInt8}, UInt),    Union{Int, UInt},  (), @__LINE__)
_declare_base(unsafe_read,  (IO, Ptr{UInt8}, UInt),    Nothing,           (), @__LINE__)

# --- Base's traits: `IntegerLike` and `HasTLength{L}` (traits §10.1, §10.4; lowering §2, §10) ----------------------
# Their operations are Base's functions over Base's types, and only `length`'s owner declares `length`'s signature: so
# they are Base's, declared here with what `@trait` makes for a library's trait (lowering §2): the open set, its
# operations for the compiler, its contract as data for the library's checks, the kept forms' memberships and
# forwarding methods, the kept forms' methods of an equation's function, and Base's types' memberships. Their methods
# exist before any code is compiled against the method table, so no load adds a method of Base's functions at them.

"""
    lengthtype(T::Type) -> Type

The type of `length(x)` for a member `x` of type `T` of [`HasTLength`](@ref): `Int` unless the member's owner defines
it (a collection whose length is a `BigInt` by its own interface defines `BigInt`).
"""
lengthtype(::Type) = Int

# An equation's function at the kept forms (lowering §2): `_equation_value(f, X)` is the value at the trait instance `X`
# of the parameter an equation `P = f(Self)` of `X` or of a supertrait defines, or `NoEquation()`. Each trait adds its
# method at its exact instances, `Type{X{P…}}`; an intersection asks its components in order. Every step is a call at
# constant types, so the value folds where the code is compiled.
"what `_equation_value` answers where no equation of the trait instance or a supertrait names the function"
struct NoEquation end
# every trait adds its method of `_equation_value` at its own instances (lowering §2), in its own module, which may
# declare `no_pirates`: the protocol is public, as any function other modules extend
public _equation_value, NoEquation
_equation_value(f::F, ::Type{X}) where {F, X} =
    X isa DataType && X.name === _ALL_TYPENAME ? _equation_value_first(f, X.parameters[1]) : NoEquation()
const _ALL_TYPENAME = unwrap_unionall(Core.All).name
_equation_value_first(f::F, ::Type{Tuple{}}) where {F} = NoEquation()
function _equation_value_first(f::F, ::Type{C}) where {F, C <: Tuple}
    v = _equation_value(f, fieldtype(C, 1))
    return v isa NoEquation ? _equation_value_first(f, tuple_type_tail(C)) : v
end

# the open sets, as `@trait` makes them (compiler §4.1)
Core.declare_global(Base, :IntegerLike, false)
Core.declare_global(Base, :HasTLength, false)
Core.@latestworld
let t = Core._abstracttype(Base, :IntegerLike, Core.svec())
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, :IntegerLike, t)
end
let L = TypeVar(:L)
    t = Core._abstracttype(Base, :HasTLength, Core.svec(L))
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, :HasTLength, t)
end
public IntegerLike, HasTLength, lengthtype
Core.@latestworld

"""
    IntegerLike

An integer type's values (traits §10.1): arithmetic closed over the type (`n + m`, `n - m`, `n * m` with `m` of the
same type, a value of the type), mixed with an `Int` through Julia's promotion (`n + 1`, a value known as `IntegerLike`
only), comparison (`isless`, which `n < m` calls, and `<=`), `one(n)`, `zero(n)`, conversion from and to `Int`
(`oftype(n, 3)`, `Int(n)`; each may raise `InexactError`). Base's members: `Signed` and `Unsigned` (`Bool` is neither:
`true + true` is an `Int`). A set of Base's, exported by the library's BaseTraits.
"""
IntegerLike

"""
    HasTLength{L}

A finite number of items, of the length type `L = lengthtype(Self)`: `length(c)::L`, expected in constant time
(traits §10.1). The member fixes `L`: code compiled for a member knows it exactly (`Int` for an `Array`). Base's
members at `HasTLength{Int}`: `AbstractArray`, `AbstractDict`, `AbstractSet`. A range of a wide integer type has its
element type as length: it is a member through `AbstractArray`, and its check fails at first use. A set of Base's,
exported by the library's BaseTraits.
"""
HasTLength

# The operations for the compiler (compiler §4.1): `(f, sig, rt, default)`, the declared signature and result, `Self` the
# trait at its parameters; a result that is `Self` is the trait
let I = IntegerLike, ops = Any[]
    for f in (+, -, *)
        push!(ops, Core.svec(f, Tuple{typeof(f), I, I}, I, nothing))
        push!(ops, Core.svec(f, Tuple{typeof(f), I, Int}, I, nothing))
    end
    push!(ops, Core.svec(isless, Tuple{typeof(isless), I, I}, Bool, nothing))
    push!(ops, Core.svec(<=, Tuple{typeof(<=), I, I}, Bool, nothing))
    push!(ops, Core.svec(one, Tuple{typeof(one), I}, I, nothing))
    push!(ops, Core.svec(zero, Tuple{typeof(zero), I}, I, nothing))
    push!(ops, Core.svec(oftype, Tuple{typeof(oftype), I, Int}, I, nothing))
    push!(ops, Core.svec(Int, Tuple{typeof(Int), I}, Int, nothing))
    ccall(:jl_set_contract_operations, Cvoid, (Any, Any), I, Core.svec(ops...))
end
let L = TypeVar(:L)
    ccall(:jl_set_contract_operations, Cvoid, (Any, Any), HasTLength,
          Core.svec(Core.svec(length, UnionAll(L, Tuple{typeof(length), HasTLength{L}}), L, nothing)))
end

# The contracts as data, for the library's checks (traits §5.10): `svec(:trait_contract, mod, params, bounds, inputs,
# supers, ops, fields, equations, attribute, concrete)`, each operation `svec(name, f, args, vararg, receiver, result,
# wherevars, hasdefault)` with its arguments as `svec(name, type)`, the types as written, evaluated in Base
let a = Core.svec(:a, :IntegerLike), bs = Core.svec(:b, :Self), bi = Core.svec(:b, :Int)
    op(name, f, args, result) = Core.svec(name, f, Core.svec(args...), false, 1, result, Core.svec(), false)
    ops = Core.svec(op(:+, +, (a, bs), :Self), op(:-, -, (a, bs), :Self), op(:*, *, (a, bs), :Self),
                    op(:+, +, (a, bi), :IntegerLike), op(:-, -, (a, bi), :IntegerLike), op(:*, *, (a, bi), :IntegerLike),
                    op(:isless, isless, (a, bs), :Bool), op(:<=, <=, (a, bs), :Bool),
                    op(:one, one, (a,), :Self), op(:zero, zero, (a,), :Self),
                    op(:oftype, oftype, (a, Core.svec(:n, :Int)), :Self), op(:Int, Int, (a,), :Int))
    ccall(:jl_set_contract, Cvoid, (Any, Any), IntegerLike,
          Core.svec(:trait_contract, Base, Core.svec(), Core.svec(), Core.svec(), Core.svec(), ops, Core.svec(),
                    Core.svec(), :none, Core.svec()))
    ccall(:jl_set_contract, Cvoid, (Any, Any), HasTLength,
          Core.svec(:trait_contract, Base, Core.svec(:L), Core.svec(nothing), Core.svec(), Core.svec(),
                    Core.svec(op(:length, length, (Core.svec(:c, :HasTLength),), :L)), Core.svec(),
                    Core.svec(Core.svec(:L, :(lengthtype(Self)))), :none, Core.svec()))
end

# the kept forms' memberships (lowering §2): `Dynamic{Z}` and `Compiled{Z}` where `Z <: X{P…}`, forwarding by `object`
let Z = TypeVar(:Z, IntegerLike)
    for K in (Core.Dynamic, Core.Compiled)
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), UnionAll(Z, K{Z}), IntegerLike, Base, :object, :field)
    end
end
let L = TypeVar(:L)
    Z = TypeVar(:Z, HasTLength{L})
    for K in (Core.Dynamic, Core.Compiled)
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), UnionAll(L, UnionAll(Z, K{Z})), HasTLength{L},
              Base, :object, :field)
    end
end
Core.@latestworld

# The kept forms' forwarding methods (lowering §2): each operation at its declared signature, `Self` the kept form at
# the receiver and the trait at every further argument, the operation called on the object. Marked so that Julia makes
# no forwarder for them and the library reads them as the contract's own.
for K in (Core.Dynamic, Core.Compiled)
    for f in (+, -, *, isless, <=)
        @eval function (::typeof($f))(a::$K{<:IntegerLike}, b::IntegerLike)
            $(Expr(:meta, :no_forwarder))
            $(Expr(:meta, :kept_forwarding))
            $f(getfield(a, :object), b)
        end
    end
    for f in (+, -, *, oftype)
        @eval function (::typeof($f))(a::$K{<:IntegerLike}, b::Int)
            $(Expr(:meta, :no_forwarder))
            $(Expr(:meta, :kept_forwarding))
            $f(getfield(a, :object), b)
        end
    end
    for f in (one, zero)
        @eval function (::typeof($f))(a::$K{<:IntegerLike})
            $(Expr(:meta, :no_forwarder))
            $(Expr(:meta, :kept_forwarding))
            $f(getfield(a, :object))
        end
    end
    @eval function (::Type{Int})(a::$K{<:IntegerLike})
        $(Expr(:meta, :no_forwarder))
        $(Expr(:meta, :kept_forwarding))
        Int(getfield(a, :object))
    end
    @eval function length(c::$K{<:HasTLength})
        $(Expr(:meta, :no_forwarder))
        $(Expr(:meta, :kept_forwarding))
        length(getfield(c, :object))
    end
end

# The kept forms' methods of the equation's function (lowering §2): at a box's type, the parameter's value at its
# trait instance, else `lengthtype`'s own answer; at a wrapper's, the object's own answer; at the values the same
@eval function _equation_value(f::F, ::Type{HasTLength{L}}) where {F, L}
    $(Expr(:meta, :no_forwarder))
    f === lengthtype && return L
    return NoEquation()
end
@eval function lengthtype(T::Type{Core.Dynamic{Z}}) where {Z}
    $(Expr(:meta, :no_forwarder))
    v = _equation_value(lengthtype, Z)
    return v isa NoEquation ? invoke(lengthtype, Tuple{Type}, T) : v
end
lengthtype(::Type{Core.Compiled{W}}) where {W} = lengthtype(W)
lengthtype(x::Core.Dynamic) = lengthtype(typeof(x))
lengthtype(x::Core.Compiled) = lengthtype(getfield(x, :object))

# Base's types' memberships (traits §10.1): by Base's abstract types
for T in (Signed, Unsigned)
    ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), T, IntegerLike, Base, nothing, :self)
end
for T in (AbstractArray, AbstractDict, AbstractSet)
    ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), T, HasTLength{Int}, Base, nothing, :self)
end
Core.@latestworld

# --- `ConvertsTo{T}`: a conversion contract (traits §10.6; open issue 274) -----------------------------------------
# The conversions other than the identity: the members are the source types, `T` the target, an input (a type converts
# to several targets, compiler §4.6). Its operation is Base's `convert`, so it is Base's, declared here as `HasTLength`
# is: no load adds a method of `convert` at its kept forms. Who may declare a membership besides the source type's owner
# is Open (open issue 281): Base declares its own types' conversions only.
Core.declare_global(Base, :ConvertsTo, false)
Core.@latestworld
let T = TypeVar(:T)
    t = Core._abstracttype(Base, :ConvertsTo, Core.svec(T))
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    ccall(:jl_set_input_params, Cvoid, (Any, UInt8), t, 0x01)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, :ConvertsTo, t)
end
public ConvertsTo
Core.@latestworld

"""
    ConvertsTo{T}

The source types of a conversion into `T` (traits §10.6): `convert(T, x)` for a member `x` returns a `T`, or raises; it
never returns another type, the value is the same kind of value, and lossless where it returns, under `isequal`. `T` is
an input: a type is a member at each target it converts to. Base's members are its widening number conversions: between
the fixed-width integers, `Bool` and `BigInt` (raising `InexactError` where the value does not fit), the floats'
widening, and the integers to the floats that hold them exactly. `Int` is no member of `ConvertsTo{Float64}` (the
conversion rounds), nor is a float of any integer's (`-0.0` becomes `0`). It has no kept forms (traits T-198): a box of
it is refused where it is made. The identity `convert(::Type{T}, x::T)`
is declared apart, for every type. A set of Base's.
"""
ConvertsTo

# the operation for the compiler (compiler §4.1): `convert(::Type{T}, x::ConvertsTo{T})::T`, the receiver the second
# argument
let T = TypeVar(:T)
    ccall(:jl_set_contract_operations, Cvoid, (Any, Any), ConvertsTo,
          Core.svec(Core.svec(convert, UnionAll(T, Tuple{typeof(convert), Type{T}, ConvertsTo{T}}), T, nothing)))
end
# the contract as data, for the library's checks (traits §5.10)
let op = Core.svec(:convert, convert, Core.svec(Core.svec(:t, :(Type{T})), Core.svec(:x, :ConvertsTo)), false, 2, :T,
                   Core.svec(), false)
    ccall(:jl_set_contract, Cvoid, (Any, Any), ConvertsTo,
          Core.svec(:trait_contract, Base, Core.svec(:T), Core.svec(nothing), Core.svec(:T), Core.svec(),
                    Core.svec(op), Core.svec(), Core.svec(), :none, Core.svec()))
end
# (no kept forms: `convert` is a function every value reaches, and Base's methods of it at the kept forms made Julia's
# method lookup report an ambiguity with the identity's methods at every value known by a set, so every `convert` there
# was left to dispatch and a closed build refused it; traits T-198, open issue 282)
# a box of `ConvertsTo{T}`, or of an intersection with it, is refused where it is made, naming why (the Opus review of
# FT-T1, U1): it would be no member, and no conversion would take it
for sig in (:(x), :(d::Core.Dynamic{X}), :(d::Core.Dynamic{Y}))
    wh = sig isa Expr && sig.args[2] == :(Core.Dynamic{Y}) ? (:(X <: ConvertsTo), :(Y <: X)) : (:(X <: ConvertsTo),)
    @eval function (::Type{Core.Dynamic{X}})($sig) where {$(wh...)}
        throw(ArgumentError(LazyString("Dynamic{", X, "}: `ConvertsTo{T}` has no kept forms, so no box holds a value ",
                                       "known by it (traits T-198); pass the value as it is")))
    end
end
# Base's types' memberships (traits §10.6): its widening number conversions, each declared by the source type's owner
# (open issue 281); lossless under `isequal`. A float to an integer is none (`-0.0` becomes `0`)
let ints = (Bool, uniontypes(BitInteger)..., BigInt), floats = uniontypes(IEEEFloat)
    member(S, T) = ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), S, ConvertsTo{T}, Base, nothing, :self)
    # between the integers: raises `InexactError` where the value does not fit
    for S in ints, T in ints
        member(S, T)
    end
    # a float to a float that holds it
    for (S, Ts) in ((Float16, (Float16, Float32, Float64)), (Float32, (Float32, Float64)), (Float64, (Float64,)))
        for T in Ts
            member(S, T)
        end
    end
    # an integer to a float whose significand holds every value of it
    for (S, Ts) in ((Bool, floats), (Int8, floats), (UInt8, floats), (Int16, (Float32, Float64)), (UInt16, (Float32, Float64)),
                    (Int32, (Float64,)), (UInt32, (Float64,)))
        for T in Ts
            member(S, T)
        end
    end
end
Core.@latestworld
