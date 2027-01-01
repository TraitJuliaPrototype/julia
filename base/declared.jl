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

# The numeric hierarchy and the order (traits §10.1, §10.6): sets of Base's, their operations Base's functions over
# Base's types, declared here with what `@trait` makes (lowering §2), below. Declared first, so that the equality family's
# kept forms (next) take `Comparable`'s `isequal` with `Equatable`'s. (`Base.Ordered` names `OrderStyle`'s value.)
for name in (:Additive, :Arithmetic, :Comparable, :Bounded, :Floatable, :IntegerLike, :FloatLike, :Elementary)
    Core.declare_global(Base, name, false)
end
Core.@latestworld
for name in (:Additive, :Arithmetic, :Comparable, :Bounded, :Floatable, :IntegerLike, :FloatLike, :Elementary)
    local t = Core._abstracttype(Base, name, Core.svec())
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, name, t)
end
public Additive, Arithmetic, Comparable, Bounded, Floatable, IntegerLike, FloatLike, Elementary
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
# Base's equality family at a kept form of `Equatable` or `Comparable` (lowering §2; traits §10.6, "the equality family is
# one unit at a kept form"): `==`, `isequal` and `isless` at two values, each kept form opened to its object at either
# argument and at both, and `hash`, so a box compares, orders and hashes as the value it holds and `isequal(a, b)` implies
# `hash(a) == hash(b)`. Each asserts its declared result. `isequal`, `isless` and `hash`, whose results are declared for
# every value, have one method per form for both sets. `==` is a `Bool` at two `Equatable`s and a `BoolLike` elsewhere:
# its forwarders are each set's, asserting a `Bool` at `Equatable`'s, and at their intersection (`IntegerLike`, `FloatLike`
# refine both), whose members are `Equatable`, one joint method per form, where the two sets' own would be ambiguous.
# Marked so that the library reads them as the contract's own.
const _EqFamily = Union{Equatable, Comparable}
for (f, E, assert) in ((isequal, _EqFamily, true), (isless, _EqFamily, true), (==, Equatable, true),
                       (==, Comparable, false), (==, Core.All{Tuple{Equatable, Comparable}}, true)),
    K in (Core.Dynamic, Core.Compiled)
    ret(call) = assert ? :($call::Bool) : call
    @eval function (::typeof($f))(a::$K{<:$E}, b::$E)
        $(Expr(:meta, :kept_forwarding))
        $(ret(:($f(getfield(a, :object), b))))
    end
    @eval function (::typeof($f))(a::$E, b::$K{<:$E})
        $(Expr(:meta, :kept_forwarding))
        $(ret(:($f(a, getfield(b, :object)))))
    end
    for K2 in (Core.Dynamic, Core.Compiled)
        @eval function (::typeof($f))(a::$K{<:$E}, b::$K2{<:$E})
            $(Expr(:meta, :kept_forwarding))
            $(ret(:($f(getfield(a, :object), getfield(b, :object)))))
        end
    end
end
# (`isequal` and `hash` are declared functions, no operation of `Equatable`: each forwarder asserts its declared result,
# as a fully typed caller does, rule 22; `hash` of one argument too, which a type may define apart)
for K in (Core.Dynamic, Core.Compiled)
    @eval function hash(a::$K{<:_EqFamily}, h::UInt)
        $(Expr(:meta, :kept_forwarding))
        hash(getfield(a, :object), h)::UInt
    end
    @eval function hash(a::$K{<:_EqFamily})
        $(Expr(:meta, :kept_forwarding))
        hash(getfield(a, :object))::UInt
    end
end

# `declare(f, sig, rt; vars, kw)`: the entry `svec(sig, rt, kw, Base, file, line)` on `f`'s TypeName, a type's own for a
# constructor (compiler §6.8),
# `sig` and `rt` in the variables `vars`, the signature wrapped in those it names. The runtime checks the entry's
# shape; the nesting of two entries and Base's own methods are checked by the gate.
function _declare_base(@nospecialize(f), @nospecialize(argtypes::Tuple), @nospecialize(rt), vars::Tuple, line::Int, @nospecialize(kw = nothing))
    # (a type called as a constructor, `IteratorSize(T)`: its callee type is `Type{f}`, its entries on its own TypeName)
    sig = Tuple{f isa Type ? Type{f} : typeof(f), argtypes...}
    for v in reverse(vars)
        sig = UnionAll(v::TypeVar, sig)
    end
    ccall(:jl_declare_signature, Cvoid, (Any, Any), f, Core.svec(sig, rt, kw, Base, Symbol(@__FILE__), line))
    nothing
end

# Tier 1, printing and errors (the plan's §5.2): what every program's error path reaches. A declared `Nothing` is not
# used: the caller has `nothing`, whatever method runs (traits §6.5).
_declare_base(show,      (IO, Any),            Nothing, (), @__LINE__)
_declare_base(show,      (IO, MIME, Any),      Nothing, (), @__LINE__)
_declare_base(print,     (IO, Vararg{Any}),    Nothing, (), @__LINE__)
_declare_base(println,   (IO, Vararg{Any}),    Nothing, (), @__LINE__)
# ... and to `stdout`; an error raised
_declare_base(show,      (Any,),               Nothing, (), @__LINE__)
_declare_base(print,     (Vararg{Any},),       Nothing, (), @__LINE__)
_declare_base(println,   (Vararg{Any},),       Nothing, (), @__LINE__)
_declare_base(error,     (Vararg{Any},),       Union{}, (), @__LINE__)
# any value is thrown, and a `catch` holds it typed `Any`: the declaration takes every value, an `Exception` or not
_declare_base(showerror, (IO, Any),            Nothing, (), @__LINE__)
_declare_base(repr,      (Any,),               String,  (), @__LINE__)
_declare_base(sprint,    (Any, Vararg{Any}),   String,  (), @__LINE__, NamedTuple{(:context, :sizehint), Tuple{Any, Integer}})
_declare_base(join,      (IO, Any, Vararg{Any}), Nothing, (), @__LINE__)
_declare_base(IOContext, (IO, Vararg{Pair}),   IOContext, (), @__LINE__)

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
_declare_base(nonmissingtype, (Type,),         Type,    (), @__LINE__)
_declare_base(isbitstype,  (Any,),             Bool,    (), @__LINE__)
_declare_base(sizeof,      (Any,),             Int,     (), @__LINE__)
for f in (isbits, ismutable, isconcretetype, isabstracttype, isstructtype)
    _declare_base(f,       (Any,),             Bool,    (), @__LINE__)
end
_declare_base(allunique,   (Any,),             Bool,    (), @__LINE__)
_declare_base(allequal,    (Any,),             Bool,    (), @__LINE__)
_declare_base(objectid,    (Any,),             UInt,    (), @__LINE__)
# A test of what a value is, and a comparison that waits for its other side (`==(x)`, given to `any` or `filter`).
_declare_base(isnothing,   (Any,),             Bool,    (), @__LINE__)
_declare_base(ismissing,   (Any,),             Bool,    (), @__LINE__)
for f in (==, !=, <, <=, >, >=, isequal, in)
    _declare_base(f,       (Any,),             Fix2{typeof(f)}, (), @__LINE__)
end
# The order picks one of the values it is given: at values of one type, one of that type.
let T = TypeVar(:T)
    _declare_base(max,     (T, T),             T,       (T,), @__LINE__)
    _declare_base(min,     (T, T),             T,       (T,), @__LINE__)
    _declare_base(clamp,   (T, T, T),          T,       (T,), @__LINE__)
    _declare_base(cmp,     (T, T),             Int,     (T,), @__LINE__)
    _declare_base(minmax,  (T, T),             Tuple{T, T}, (T,), @__LINE__)
end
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
# A stream's properties (`get(io, :compact, false)`): `IO`'s contract states `Any`, for a property holds any value. A reader with a default of
# a plain value type gets a value of the default's type: what an `IOContext` sets for a key is of the type its readers give, and a type
# where they give one (`:typeinfo`). A default `nothing` states no type, nor does a tuple: a method of a stream is held to this at each kind
# of default, and a tuple of any items is no kind of its own.
_declare_base(haskey,       (IO, Any),                 Bool,              (), @__LINE__)
_declare_base(get,          (IO, Any, Type),           Type,              (), @__LINE__)
let T = TypeVar(:T, Union{Number, AbstractString, AbstractChar, Symbol, Module})
    _declare_base(get,      (IO, Any, T),              T,                 (T,), @__LINE__)
end

# Text: `string(x)` of any value is a string, its own type where it is one (`string(s::SubString)` is `s`), and `String(s)` of a string a
# `String`. A string's length, in characters or code units, is an `Int`.
_declare_base(string,       (Any,),                    AbstractString,    (), @__LINE__)
_declare_base(string,       (Union{Type, Number, AbstractChar, Symbol, Nothing, Missing, Tuple, AbstractArray, AbstractDict, AbstractSet},), String, (), @__LINE__)
_declare_base(string,       (Any, Any, Vararg{Any}),   AbstractString,    (), @__LINE__)
# (an interpolation with text of its own, `"x = $x"`; a string type of a package's joins values of its own to one of its own)
_declare_base(string,       (String, Any, Vararg{Any}), String,           (), @__LINE__)
_declare_base(string,       (Any, String, Vararg{Any}), String,           (), @__LINE__)
# (the items may be annotated strings, whose joined text is one: no `String` is stated)
_declare_base(join,         (Union{Tuple, AbstractArray, AbstractDict, AbstractSet, Generator, KeySet, ValueIterator, AbstractString, Iterators.Reverse}, Vararg{Any}),
              AbstractString, (), @__LINE__)
let Text = Union{AbstractChar, AbstractString}
    _declare_base(*,        (Text, Text, Vararg{Text}), AbstractString,   (), @__LINE__)
end
for f in (lpad, rpad)
    _declare_base(f,        (Any, Integer, Vararg{Union{AbstractChar, AbstractString}}), AbstractString, (), @__LINE__)
end
# (every string converts to a `String`, by one method of Base's)
_declare_base(convert,      (Type{String}, AbstractString), String,       (), @__LINE__)
# A number, or another value of a stated type, from text: `parse` raises where the text is none, `tryparse` returns `nothing`.
let T = TypeVar(:T)
    _declare_base(parse,    (Type{T}, AbstractString), T,                 (T,), @__LINE__)
    _declare_base(tryparse, (Type{T}, AbstractString), Union{Nothing, T}, (T,), @__LINE__)
end
_declare_base(String,       (AbstractString,),         String,            (), @__LINE__)
_declare_base(length,       (AbstractString,),         Int,               (), @__LINE__)
_declare_base(ncodeunits,   (AbstractString,),         Int,               (), @__LINE__)
# `isempty` of a container or a string is a test.
_declare_base(isempty,      (Union{AbstractArray, AbstractDict, AbstractSet, AbstractString},), Bool, (), @__LINE__)

# A copy of an `Array` is one of the same items. Of another array nothing is stated: its copy is what its own `similar` makes.
let T = TypeVar(:T), N = TypeVar(:N)
    _declare_base(copy,     (Array{T,N},),             Array{T,N},        (T, N), @__LINE__)
end

# --- Who defines a method of Base's container functions (compiler §1.2; traits §12.2) ------------------------------------
# A method of these is its author's own by a type at the argument that is read or written, the first, and by no other: a
# method of `setindex!` for a value's type, `setindex!(A, v::Mine, i)`, is a pirate's, and so is one for a tuple of one's
# own types. The value's owner writes how it is stored: a method of `convert`. So a call is settled where the container is
# known, whatever value or state stands beside it (Lemma O). Chosen by a census of packages: each owns every method it has
# of these by that argument. A function given first (`get!(f, d, k)`) moves the container to the second place, so at three
# of them the first two count. `getindex` has methods owned by an index (`getindex(::Vector, ::MyIndex)`), so all its
# arguments count; only a tuple of one's own types makes none one's own.
for (mask, fs) in ((0x01, (setproperty!, setindex!, getproperty, propertynames, push!, append!, pushfirst!, insert!, iterate,
                           indexed_iterate, length, isempty, first, last, firstindex, lastindex, size, axes, haskey,
                           popfirst!, delete!, deleteat!, empty!, resize!, fill!)),
                   (0x03, (get, get!, pop!)), (0xff, (getindex,)))
    for f in fs
        local tn = typeof(f).name
        ccall(:jl_set_owner_arguments, Cvoid, (Any, Any, UInt8), tn.module, tn.singletonname, mask)
    end
end

# --- Julia's own containers (traits §10.4): one row per form of a call, at `Array`, `Dict` and `Set` themselves,
# where no package has a method of its own. A row states the result and what it asks of the arguments. Where an argument
# does not count (above) and its place is the container's own variable, the function converts it (`push!(v, x)` stores
# `convert(T, x)`), so a value that `convert` is stated to take to `T` stands there too; the check asks that.
let T = TypeVar(:T), N = TypeVar(:N), K = TypeVar(:K), V = TypeVar(:V), D = TypeVar(:D), Index = Union{Integer, CartesianIndex},
    VectorPairs = UnionAll(T, Pairs{Int, T, LinearIndices{1, Tuple{OneTo{Int}}}, Vector{T}}),
    Some = Union{UnitRange{Int}, OneTo{Int}, StepRange{Int,Int}, Vector{Int}, Vector{Bool}, BitVector, Colon}
    _declare_base(push!,           (Vector{T}, T, Vararg{T}),           Vector{T},      (T,),   @__LINE__)
    _declare_base(pushfirst!,      (Vector{T}, T, Vararg{T}),           Vector{T},      (T,),   @__LINE__)
    _declare_base(insert!,         (Vector{T}, Integer, T),             Vector{T},      (T,),   @__LINE__)
    for f in (append!, prepend!)
        _declare_base(f,           (Vector{T}, Vector{T}),              Vector{T},      (T,),   @__LINE__)
    end
    _declare_base(keepat!,         (Vector{T}, Any),                    Vector{T},      (T,),   @__LINE__)
    _declare_base(popat!,          (Vector{T}, Integer),                T,              (T,),   @__LINE__)
    _declare_base(copy!,           (Array{T,N}, Array{T}),              Array{T,N},     (T, N), @__LINE__)
    _declare_base(empty,           (Vector{T},),                        Vector{T},      (T,),   @__LINE__)
    _declare_base(replace,         (Vector{T}, Vararg{Pair{T,T}}),      Vector{T},      (T,),   @__LINE__)
    _declare_base(pop!,            (Vector{T},),                        T,              (T,),   @__LINE__)
    _declare_base(popfirst!,       (Vector{T},),                        T,              (T,),   @__LINE__)
    _declare_base(deleteat!,       (Vector{T}, Any),                    Vector{T},      (T,),   @__LINE__)
    _declare_base(empty!,          (Vector{T},),                        Vector{T},      (T,),   @__LINE__)
    _declare_base(resize!,         (Vector{T}, Integer),                Vector{T},      (T,),   @__LINE__)
    _declare_base(fill!,           (Array{T,N}, T),                     Array{T,N},     (T, N), @__LINE__)
    _declare_base(copyto!,         (Array{T,N}, Array{T}),              Array{T,N},     (T, N), @__LINE__)
    _declare_base(copyto!,         (Array{T,N}, Integer, Array{T}, Integer, Integer), Array{T,N}, (T, N), @__LINE__)
    _declare_base(vcat,            (Vector{T}, Vararg{Vector{T}}),      Vector{T},      (T,),   @__LINE__)
    _declare_base(vcat,            (Matrix{T}, Vararg{Matrix{T}}),      Matrix{T},      (T,),   @__LINE__)
    # (vectors alone are joined by a comprehension, whose item type is the items' own)
    _declare_base(hcat,            (Matrix{T}, Vararg{VecOrMat{T}}),    Matrix{T},      (T,),   @__LINE__)
    _declare_base(hcat,            (Vector{T}, Matrix{T}, Vararg{VecOrMat{T}}), Matrix{T}, (T,), @__LINE__)
    _declare_base(permutedims,     (VecOrMat{T},),                      Matrix{T},      (T,),   @__LINE__)
    _declare_base(vec,             (Array{T},),                         Vector{T},      (T,),   @__LINE__)
    _declare_base(reverse,         (Array{T,N},),                       Array{T,N},     (T, N), @__LINE__, NamedTuple{(:dims,), Tuple{Union{Colon, Integer, Tuple{Vararg{Integer}}}}})
    _declare_base(reverse!,        (Array{T,N},),                       Array{T,N},     (T, N), @__LINE__, NamedTuple{(:dims,), Tuple{Union{Colon, Integer, Tuple{Vararg{Integer}}}}})
    for f in (reverse, reverse!)
        _declare_base(f,           (Vector{T}, Integer, Vararg{Integer}), Vector{T},    (T,),   @__LINE__)
    end
    _declare_base(identity,        (T,),                                T,              (T,),   @__LINE__)
    _declare_base(deepcopy,        (T,),                                T,              (T,),   @__LINE__)
    for f in (zeros, ones)
        _declare_base(f,           (Type{T}, Integer),                  Vector{T},      (T,),   @__LINE__)
        _declare_base(f,           (Type{T}, Integer, Integer),         Matrix{T},      (T,),   @__LINE__)
        _declare_base(f,           (Type{T}, NTuple{N, Integer}),       Array{T,N},     (T, N), @__LINE__)
    end
    _declare_base(getindex,        (Array{T,N}, Vararg{Index}),         T,              (T, N), @__LINE__)
    # (a part: a dimension for each index that is no number)
    for n in 1:3, k in 1:2^n-1
        at = ntuple(j -> (k >> (j - 1)) & 1 == 1 ? Some : Integer, n)
        _declare_base(getindex,    (Array{T}, at...),                   Array{T, count_ones(k)}, (T,), @__LINE__)
        _declare_base(setindex!,   (Array{T,N}, Array{T}, at...),       Array{T,N},     (T, N), @__LINE__)
    end
    _declare_base(setindex!,       (Array{T,N}, T, Vararg{Index}),      Array{T,N},     (T, N), @__LINE__)
    _declare_base(iterate,         (Array{T,N},),                       Union{Nothing, Tuple{T, Int}}, (T, N), @__LINE__)
    _declare_base(iterate,         (Array{T,N}, Int),                   Union{Nothing, Tuple{T, Int}}, (T, N), @__LINE__)
    _declare_base(indexed_iterate, (Array{T,N}, Int),                   Tuple{T, Int},  (T, N), @__LINE__)
    _declare_base(indexed_iterate, (Array{T,N}, Int, Int),              Tuple{T, Int},  (T, N), @__LINE__)
    _declare_base(length,          (Union{Array, Dict, Set},),          Int,            (),     @__LINE__)
    _declare_base(length,          (Union{Iterators.Zip{<:Tuple{Vararg{Union{Array, UnitRange{Int}, OneTo{Int}}}}}, Iterators.Enumerate{<:Array}, Iterators.Reverse{<:Array}},), Int, (), @__LINE__)
    _declare_base(size,            (Array{T,N},),                       NTuple{N, Int}, (T, N), @__LINE__)
    _declare_base(size,            (AbstractArray, Integer),            Int,            (),     @__LINE__)
    _declare_base(first,           (Vector{T},),                        T,              (T,),   @__LINE__)
    _declare_base(last,            (AbstractArray{T,N},),               T,              (T, N), @__LINE__)
    _declare_base(lastindex,       (Array,),                            Int,            (),     @__LINE__)
    _declare_base(eachindex,       (Array,),                            OneTo{Int},     (),     @__LINE__)
    _declare_base(axes,            (Array{T,N},),                       NTuple{N, OneTo{Int}}, (T, N), @__LINE__)
    _declare_base(axes,            (Array, Integer),                    OneTo{Int},     (),     @__LINE__)
    for f in (firstindex, lastindex)
        _declare_base(f,           (Array, Integer),                    Int,            (),     @__LINE__)
    end
    _declare_base(keys,            (Vector,),                           LinearIndices{1, Tuple{OneTo{Int}}}, (), @__LINE__)
    _declare_base(keys,            (Matrix,),                           CartesianIndices{2, NTuple{2, OneTo{Int}}}, (), @__LINE__)
    _declare_base(CartesianIndices, (Array{T,N},),                      CartesianIndices{N, NTuple{N, OneTo{Int}}}, (T, N), @__LINE__)
    for (A, R) in ((Array, Array{T,N}), (Vector, Vector{T}), (Matrix, Matrix{T}))
        _declare_base(A,           (R,),                                R,              A === Array ? (T, N) : (T,), @__LINE__)
    end
    _declare_base(similar,         (Array{T,N},),                       Array{T,N},     (T, N), @__LINE__)
    _declare_base(similar,         (Array{T,N}, Type{D}),               Array{D,N},     (T, N, D), @__LINE__)
    for (A, R, v) in ((Array{T}, T, T), (Array, D, D)), (ds, n) in (((Integer,), 1), ((Integer, Integer), 2), ((NTuple{N, Int},), N))
        _declare_base(similar,     (A, (R === T ? () : (Type{D},))..., ds...), Array{R,n}, n === N ? (v, N) : (v,), @__LINE__)
    end
    _declare_base(LinearIndices,   (Array{T,N},),                       LinearIndices{N, NTuple{N, OneTo{Int}}}, (T, N), @__LINE__)
    _declare_base(eachindex,       (Array, Array, Vararg{Array}),       OneTo{Int},     (),     @__LINE__)
    _declare_base(firstindex,      (Array,),                            Int,            (),     @__LINE__)
    _declare_base(isassigned,      (Array, Vararg{Integer}),            Bool,           (),     @__LINE__)
    _declare_base(checkbounds,     (AbstractArray, Vararg{Any}),        Nothing,        (),     @__LINE__)
    _declare_base(checkbounds,     (Type{Bool}, AbstractArray, Vararg{Any}), Bool,      (),     @__LINE__)
    _declare_base(only,            (Array{T,N},),                       T,              (T, N), @__LINE__)
    for f in (maximum, minimum)
        _declare_base(f,           (Array{T,N},),                       T,              (T, N), @__LINE__)
    end
    _declare_base(first,           (Iterators.Reverse{Vector{T}},),     T,              (T,),   @__LINE__)
    _declare_base(last,            (Iterators.Reverse{Vector{T}},),     T,              (T,),   @__LINE__)
    _declare_base(sort,            (Vector{T},),                        Vector{T},      (T,),   @__LINE__)
    _declare_base(sort!,           (Vector{T},),                        Vector{T},      (T,),   @__LINE__)
    _declare_base(partialsort,     (Vector{T}, Integer),                T,              (T,),   @__LINE__)
    _declare_base(repeat,          (Vector{T}, Integer),                Vector{T},      (T,),   @__LINE__)
    _declare_base(repeat,          (VecOrMat{T}, Integer, Integer),     Matrix{T},      (T,),   @__LINE__)
    _declare_base(repeat,          (Matrix{T}, Integer),                Matrix{T},      (T,),   @__LINE__)
    for f in (rotl90, rotr90, rot180)
        _declare_base(f,           (Matrix{T},),                        Matrix{T},      (T,),   @__LINE__)
    end
    # (an item drawn, of the generator given first or the task's: `Random`'s methods)
    _declare_base(rand,            (Vector{T},),                        T,              (T,),   @__LINE__)
    _declare_base(rand,            (Any, Vector{T}),                    T,              (T,),   @__LINE__)
    _declare_base(rand,            (Vector{T}, Integer),                Vector{T},      (T,),   @__LINE__)
    _declare_base(rand,            (Any, Vector{T}, Integer),           Vector{T},      (T,),   @__LINE__)
    _declare_base(reduce,          (typeof(vcat), Vector{Vector{T}}),   Vector{T},      (T,),   @__LINE__)
    _declare_base(reduce,          (typeof(hcat), Vector{Vector{T}}),   Matrix{T},      (T,),   @__LINE__)
    _declare_base(circshift,       (Array{T,N}, Any),                   Array{T,N},     (T, N), @__LINE__)
    _declare_base(reshape,         (Array{T}, Integer),                 Vector{T},      (T,),   @__LINE__)
    _declare_base(reshape,         (Array{T}, Colon),                   Vector{T},      (T,),   @__LINE__)
    for ds in ((Integer, Integer), (Colon, Integer), (Integer, Colon))
        _declare_base(reshape,     (Array{T}, ds...),                   Matrix{T},      (T,),   @__LINE__)
    end
    _declare_base(splice!,         (Vector{T}, Integer),                T,              (T,),   @__LINE__)
    _declare_base(splice!,         (Vector{T}, UnitRange{Int}),         Vector{T},      (T,),   @__LINE__)
    _declare_base(extrema,         (Array{T,N},),                       Tuple{T, T},    (T, N), @__LINE__)
    for f in (findmax, findmin)
        _declare_base(f,           (Vector{T},),                        Tuple{T, Int},  (T,),   @__LINE__)
    end
    # a part of an array, seen in place, its items at equal steps
    let I = TypeVar(:I), P = TypeVar(:P, Array{T}), S = SubArray{T, N, P, I, true}, vs = (T, N, P, I), O = Slice{OneTo{Int}}, U = UnitRange{Int}
        for (C, at, d) in ((Vector{T}, (U,), 1), (Vector{T}, (Colon,), 1), (Matrix{T}, (Colon, Int), 1), (Matrix{T}, (Int, Colon), 1), (Matrix{T}, (U, Int), 1), (Matrix{T}, (Int, U), 1), (Matrix{T}, (Colon, U), 2))
            _declare_base(view,    (C, at...),                          SubArray{T, d, C, Tuple{Any[i === Colon ? O : i for i in at]...}, true}, (T,), @__LINE__)
        end
        _declare_base(getindex,    (S, Vararg{Integer}),                T,              vs,     @__LINE__)
        _declare_base(setindex!,   (S, T, Vararg{Integer}),             S,              vs,     @__LINE__)
        for f in (length, firstindex, lastindex)
            _declare_base(f,       (S,),                                Int,            vs,     @__LINE__)
        end
        _declare_base(size,        (S,),                                NTuple{N, Int}, vs,     @__LINE__)
        _declare_base(axes,        (S,),                                NTuple{N, OneTo{Int}}, vs, @__LINE__)
        _declare_base(axes,        (S, Integer),                        OneTo{Int},     vs,     @__LINE__)
        _declare_base(eachindex,   (S,),                                OneTo{Int},     vs,     @__LINE__)
        _declare_base(copy,        (S,),                                Array{T,N},     vs,     @__LINE__)
        _declare_base(_array_for,  (Type{D}, S, HasShape{N}),           Array{D,N},     (vs..., D), @__LINE__)
        for state in ((), (Int,))
            _declare_base(iterate, (S, state...),                       Union{Nothing, Tuple{T, Int}}, vs, @__LINE__)
        end
        # an array's columns and rows, and the parts of a vector, each seen in place
        for (f, at, X) in ((eachcol, Tuple{O, Int}, ColumnSlices), (eachrow, Tuple{Int, O}, RowSlices))
            C = X{Matrix{T}, Tuple{OneTo{Int}}, SubArray{T, 1, Matrix{T}, at, true}}
            _declare_base(f,       (Matrix{T},),                        C,              (T,),   @__LINE__)
            _declare_base(length,  (C,),                                Int,            (T,),   @__LINE__)
            _declare_base(_array_for, (Type{D}, C, HasShape{1}),        Vector{D},      (T, D), @__LINE__)
            for state in ((), (Tuple{OneTo{Int}, Int},))
                _declare_base(iterate, (C, state...),                   Union{Nothing, Tuple{SubArray{T, 1, Matrix{T}, at, true}, Tuple{OneTo{Int}, Int}}}, (T,), @__LINE__)
            end
        end
        let C = Iterators.PartitionIterator{Vector{T}}
            _declare_base(Iterators.partition, (Vector{T}, Integer),    C,              (T,),   @__LINE__)
            _declare_base(length,  (C,),                                Int,            (T,),   @__LINE__)
            for state in ((), (Int,))
                _declare_base(iterate, (C, state...),                   Union{Nothing, Tuple{SubArray{T, 1, Vector{T}, Tuple{U}, true}, Int}}, (T,), @__LINE__)
            end
        end
    end
    for f in (unique, unique!)
        _declare_base(f,           (Vector{T},),                        Vector{T},      (T,),   @__LINE__)
    end
    _declare_base(unique,          (Set{T},),                           Vector{T},      (T,),   @__LINE__)
    for (fs, C) in (((union, intersect, setdiff, symdiff), Vector{T}), ((union, intersect, setdiff, symdiff), Set{T}), ((union!, intersect!, setdiff!, symdiff!), Vector{T}), ((union!, intersect!, setdiff!, symdiff!), Set{T})), f in fs
        _declare_base(f,           (C, Vararg{Union{Vector{T}, Set{T}}}), C,            (T,),   @__LINE__)
    end
    # (whether the items of one are in the other: compared by `in`, each answer a `Bool`)
    for f in (issubset, ⊇, ⊈, ⊉, ⊊, ⊋, issetequal)
        _declare_base(f,           (Union{Array, Set, KeySet}, Union{Array, Set, KeySet}), Bool, (), @__LINE__)
    end
    for (C, vs) in ((Vector{T}, (T,)), (Set{T}, (T,)), (Dict{K,V}, (K, V)))
        _declare_base(sizehint!,   (C, Integer),                        C,              vs,     @__LINE__)
    end
    # a pair
    _declare_base(first,           (Pair{K,V},),                        K,              (K, V), @__LINE__)
    _declare_base(last,            (Pair{K,V},),                        V,              (K, V), @__LINE__)
    _declare_base(reverse,         (Pair{K,V},),                        Pair{V,K},      (K, V), @__LINE__)
    for f in (first, last)
        _declare_base(f,           (Vector{T}, Integer),                Vector{T},      (T,),   @__LINE__)
    end
    _declare_base(get,             (Array{T,N}, Integer, D),            Union{T, D},    (T, N, D), @__LINE__)
    _declare_base(collect,         (AbstractArray{T,N},),               Array{T,N},     (T, N), @__LINE__)
    _declare_base(collect,         (Type{T}, Array{T,N}),               Array{T,N},     (T, N), @__LINE__)
    _declare_base(pairs,           (Vector{T},),                        VectorPairs{T}, (T,),   @__LINE__)
    # what a comprehension is stored in: its element type, the iterator's shape
    _declare_base(_array_for,      (Type{T}, Array{V,N}, HasShape{N}),  Array{T,N},     (T, V, N), @__LINE__)
    _declare_base(_array_for,      (Type{T}, Union{OneTo{Int}, UnitRange{Int}, StepRange{Int,Int}}, HasShape{1}), Vector{T}, (T,), @__LINE__)
    _declare_base(_array_for,      (Type{T}, Any, HasLength),           Vector{T},      (T,),   @__LINE__)
    # any dictionary, at a key of its own type: an item it holds, or the default given (`pairs(v)[[1, 2]]` is a vector's part)
    _declare_base(getindex,        (AbstractDict{K,V}, K),              V,              (K, V), @__LINE__)
    _declare_base(get,             (AbstractDict{K,V}, Any, D),         Union{V, D},    (K, V, D), @__LINE__)
    _declare_base(haskey,          (AbstractDict{K}, K),                Bool,           (K,),   @__LINE__)
    _declare_base(delete!,         (AbstractDict{K,V}, Any),            AbstractDict{K,V}, (K, V), @__LINE__)
    # a dictionary: a key is compared by `isequal` and `hash`, which every value has, and converted where it is stored
    _declare_base(getindex,        (Dict{K,V}, Any),                    V,              (K, V), @__LINE__)
    _declare_base(setindex!,       (Dict{K,V}, V, K),                   Dict{K,V},      (K, V), @__LINE__)
    _declare_base(push!,           (Dict{K,V}, Pair{K,V}),              Dict{K,V},      (K, V), @__LINE__)
    _declare_base(haskey,          (Dict, Any),                         Bool,           (),     @__LINE__)
    _declare_base(get,             (Dict{K,V}, Any, D),                 Union{V, D},    (K, V, D), @__LINE__)
    _declare_base(get,             (Core.Callable{Tuple{}, D}, Dict{K,V}, Any), Union{V, D}, (K, V, D), @__LINE__)
    _declare_base(get!,            (Dict{K,V}, K, V),                   V,              (K, V), @__LINE__)
    _declare_base(get!,            (Core.Callable{Tuple{}, V}, Dict{K,V}, K), V,        (K, V), @__LINE__)
    _declare_base(delete!,         (Dict{K,V}, Any),                    Dict{K,V},      (K, V), @__LINE__)
    _declare_base(empty!,          (Dict{K,V},),                        Dict{K,V},      (K, V), @__LINE__)
    _declare_base(pop!,            (Dict{K,V}, Any),                    V,              (K, V), @__LINE__)
    _declare_base(iterate,         (Dict{K,V},),                        Union{Nothing, Tuple{Pair{K,V}, Int}}, (K, V), @__LINE__)
    _declare_base(iterate,         (Dict{K,V}, Int),                    Union{Nothing, Tuple{Pair{K,V}, Int}}, (K, V), @__LINE__)
    _declare_base(copy,            (Dict{K,V},),                        Dict{K,V},      (K, V), @__LINE__)
    for f in (merge, merge!)
        _declare_base(f,           (Dict{K,V}, Vararg{Dict{K,V}}),      Dict{K,V},      (K, V), @__LINE__)
    end
    for f in (mergewith, mergewith!)
        _declare_base(f,           (Core.Callable{Tuple{V,V}, V}, Dict{K,V}, Vararg{Dict{K,V}}), Dict{K,V}, (K, V), @__LINE__)
    end
    for f in (empty, pairs)
        _declare_base(f,           (Dict{K,V},),                        Dict{K,V},      (K, V), @__LINE__)
    end
    _declare_base(copy!,           (Dict{K,V}, Dict{K,V}),              Dict{K,V},      (K, V), @__LINE__)
    _declare_base(pop!,            (Dict{K,V}, Any, D),                 Union{V, D},    (K, V, D), @__LINE__)
    _declare_base(Dict,            (Pair{K,V}, Vararg{Pair{K,V}}),      Dict{K,V},      (K, V), @__LINE__)
    _declare_base(Dict,            (Pairs{K,V},),                       Dict{K,V},      (K, V), @__LINE__)
    _declare_base(collect,         (Dict{K,V},),                        Vector{Pair{K,V}}, (K, V), @__LINE__)
    _declare_base(keys,            (Dict{K,V},),                        KeySet{K, Dict{K,V}}, (K, V), @__LINE__)
    _declare_base(values,          (Dict{K,V},),                        ValueIterator{Dict{K,V}}, (K, V), @__LINE__)
    _declare_base(collect,         (KeySet{K, Dict{K,V}},),             Vector{K},      (K, V), @__LINE__)
    _declare_base(collect,         (ValueIterator{Dict{K,V}},),         Vector{V},      (K, V), @__LINE__)
    for state in ((), (Int,))
        _declare_base(iterate,     (KeySet{K, Dict{K,V}}, state...),    Union{Nothing, Tuple{K, Int}}, (K, V), @__LINE__)
        _declare_base(iterate,     (ValueIterator{Dict{K,V}}, state...), Union{Nothing, Tuple{V, Int}}, (K, V), @__LINE__)
        _declare_base(iterate,     (VectorPairs{V}, state...),          Union{Nothing, Tuple{Pair{Int,V}, Int}}, (V,), @__LINE__)
    end
    _declare_base(push!,           (Set{T}, T),                         Set{T},         (T,),   @__LINE__)
    _declare_base(Set,             (Array{T,N},),                       Set{T},         (T, N), @__LINE__)
    for f in (copy, empty, empty!)
        _declare_base(f,           (Set{T},),                           Set{T},         (T,),   @__LINE__)
    end
    _declare_base(copy!,           (Set{T}, Set{T}),                    Set{T},         (T,),   @__LINE__)
    _declare_base(delete!,         (Set{T}, Any),                       Set{T},         (T,),   @__LINE__)
    _declare_base(pop!,            (Set{T},),                           T,              (T,),   @__LINE__)
    _declare_base(pop!,            (Set{T}, Any),                       T,              (T,),   @__LINE__)
    _declare_base(==,              (Set, Set),                          Bool,           (),     @__LINE__)
    _declare_base(collect,         (Set{T},),                           Vector{T},      (T,),   @__LINE__)
    _declare_base(iterate,         (Set{T},),                           Union{Nothing, Tuple{T, Int}}, (T,), @__LINE__)
    _declare_base(iterate,         (Set{T}, Int),                       Union{Nothing, Tuple{T, Int}}, (T,), @__LINE__)
end
# The tests over a container, in two rows each, as `==` (above): `Bool` where the items are compared, or answer, with one;
# a `BoolLike` elsewhere, for `missing in x` is `missing`.
let A = TypeVar(:A, Equatable), B = TypeVar(:B, Equatable), T = TypeVar(:T), N = TypeVar(:N)
    _declare_base(in,  (Any, Any),                                      BoolLike,       (),     @__LINE__)
    _declare_base(in,  (A, Array{B,N}),                                 Bool,           (A, B, N), @__LINE__)
    _declare_base(in,  (Any, Union{Set, KeySet}),                       Bool,           (),     @__LINE__)
    # (whether two have no item in common: two arrays by their items' `==`, as `in` does, which may be `missing`; a set by its hashes)
    _declare_base(isdisjoint, (Array{A}, Array{B}),                     Bool,           (A, B), @__LINE__)
    _declare_base(isdisjoint, (Union{Set, KeySet}, Union{Array, Set, KeySet}), Bool,    (),     @__LINE__)
    _declare_base(isdisjoint, (Array, Union{Set, KeySet}),              Bool,           (),     @__LINE__)
    for f in (any, all)
        _declare_base(f, (Any,),                                        BoolLike,       (),     @__LINE__)
        _declare_base(f, (Any, Any),                                    BoolLike,       (),     @__LINE__)
        _declare_base(f, (Core.Callable{Tuple{T}, Bool}, Array{T,N}),   Bool,           (T, N), @__LINE__)
    end
end
# A sum of floats is one; an integer's may be wider than its items (`Int8` sums to an `Int`), so none is stated.
let T = TypeVar(:T, FloatLike), N = TypeVar(:N)
    _declare_base(sum, (Array{T,N},),                                   T,              (T, N), @__LINE__)
end
# A number rounded to an integer type (`round(Int, x)`): one of it, or an error
let T = TypeVar(:T, Integer)
    for f in (round, trunc, floor, ceil)
        _declare_base(f, (Type{T}, FloatLike),                          T,              (T,),   @__LINE__)
    end
end

# --- Base's traits: the numeric hierarchy, `Comparable`, `Bounded`, and `HasTLength{L}` (traits §10.1, §10.4, §10.6;
# lowering §2, §10) ---------------------------------------------------------------------------------------------------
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

# the open set `HasTLength`, as `@trait` makes it (compiler §4.1); the numeric sets are declared above
Core.declare_global(Base, :HasTLength, false)
Core.@latestworld
let L = TypeVar(:L)
    t = Core._abstracttype(Base, :HasTLength, Core.svec(L))
    ccall(:jl_set_open_set, Cvoid, (Any,), t)
    Core._setsuper!(t, Any)
    Core._typebody!(false, t)
    Core.declare_const(Base, :HasTLength, t)
end
public HasTLength, lengthtype
Core.@latestworld

"""
    Additive

Addition closed over a type (traits §10.6): `a + b`, `a - b` with `b` of the same type, and `zero(a)` and `zero(T)` at
the member's type, each a value of the type. The contract is same-type: a member's `+` at two of its values returns its own type, and may wrap at the
member's width (the fixed-width integers add modulo 2^n). Laws: `+` is commutative; `zero(a)` is its identity under
`==`; for the members whose `+` is exact (the integers, `Rational`), `+` is associative and `(a + b) - b == a`. It
leaves equality and order out: a symbolic number, whose `==` is an expression, is an `Additive`. Base's members: by
`Arithmetic`. A set of Base's.
"""
Additive

"""
    Arithmetic <: Additive

A ring's operations closed over a type (traits §10.6): those of `Additive`, `a * b` with `b` of the same type,
`one(a)`, and `oftype(a, n::Int)` and `convert(T, n::Int)`, the `Int` `n` as a value of the type (which may raise `InexactError`); so an `Int`
is stored in a `Vector{T}`, a field or a result of the type. Laws: `*` is commutative; `one(a)` is its identity; `oftype(a, 0) == zero(a)`, `oftype(a, 1) == one(a)`; for the members whose
arithmetic is exact, `*` is associative and distributes over `+`. Base's members: `IntegerLike` and `FloatLike`
members, `Rational` of the integers, `Complex` of the integers, the floats and the rationals. A set of Base's.
"""
Arithmetic

"""
    Base.Comparable

A total order (traits §10.6): `isless(a, b)` and `isequal(a, b)` with `b` of the same type, each a `Bool`. Laws: exactly
one of `isless(a, b)`, `isless(b, a)`, `isequal(a, b)` holds, and `isless` is transitive. `Float64` is a member: `NaN`
is last, `-0.0` before `0.0`. `<` stays IEEE and outside the trait; sorting calls `isless`. Base's members: by
`IntegerLike` and `FloatLike`, `Rational` of the integers, and `Bool`, `Char`, `String`, `SubString{String}`, `Symbol`. A set of Base's, exported by the library's BaseTraits
(`Base.Ordered` names `OrderStyle`'s value).
"""
Comparable

"""
    Bounded

The least and the greatest value of a type (traits §10.6): `typemin(a)`, `typemax(a)`, each a value of the type. Law:
`typemin(a) <= a <= typemax(a)`; each at the type too, `typemax(T)`. Base's members: the fixed-width integers; `BigInt` has no bound, and a float's
`typemax` is its infinity (`FloatLike`). A set of Base's.
"""
Bounded

"""
    Floatable

A number that has a `Float64`: `Float64(x)`, the nearest one (traits §10.6). It rounds where the type holds more than a `Float64`
does (`Float64(2^60 + 1)`); a conversion that keeps the value is `ConvertsTo{Float64}`'s. `convert(Float64, x)` is `Float64(x)`, so it is stored
in a `Vector{Float64}`, a field or a result of that type. `Real` states no such thing: a dual
number is a `Real` and refuses it, for its derivative would be lost. Base's members: `Bool`, the integers, the floats, `Rational` of the
integers. It takes no arithmetic with it: write `Float64(x)` first. A set of Base's, exported by the library's BaseTraits.
"""
Floatable

"""
    IntegerLike <: All{Arithmetic, Equatable, Comparable, Floatable}

An integer type's values (traits §10.1): `Arithmetic` (`n + m`, `n - m`, `n * m` with `m` of the same type, `zero(n)`,
`one(n)`, `oftype(n, 3)`), mixed with an `Int` on either side through Julia's promotion (`n + 1`, a value known as `IntegerLike` only),
`==` a `Bool` (`Equatable`), the order (`isless`, which sorting calls, `<` and `<=`), `==`, `<` and `<=` also beside an `Int`, `abs`, `iszero`, `Int(n)` (which may raise
`InexactError`; so it is stored in a `Vector{Int}`) and `Float64(n)` (`Floatable`). `+` wraps at a fixed-width member's width; the laws of the integers over ℤ (`isless(n, n + one(n))`, an
order kept by `+`) hold for the members that do not wrap, `BigInt`. Base's members: the fixed-width integers and
`BigInt` (`Bool` is none: `true + true` is an `Int`). A set of Base's, exported by the library's BaseTraits.
"""
IntegerLike

"""
    FloatLike <: All{Arithmetic, Equatable, Comparable}

A floating-point type's values (traits §10.6): `Arithmetic` and what it determines with a quotient, a root and an order.
- `a / b` with `b` of the same type; `+`, `-`, `*`, `/`, `==`, `<`, `<=` with an `Int` on either side; `inv(a)`, `a ^ n`, `abs2(a)`;
- `isnan(a)`, `isfinite(a)`, `isinf(a)`, `iszero(a)`, `sign(a)`, `abs(a)`, `sqrt(a)`, `hypot(a, b)`, `float(a)`, which is `a`;
- IEEE `a < b` and `a <= b` (a `NaN` compares false), `max` and `min`, also with an `Int` on either side, and `clamp`;
- `eps(a)`, the gap to the next value, `typemax(a)`, the infinity; `eps(T)` and `typemax(T)` at the type;
- `oftype(a, x::Float64)` and `convert(T, x::Float64)`, a literal or a `Float64` as a value of the type (a `Float32` member computes
  in `Float32`); so a `Float64` is stored in a `Vector{T}`, a field or a result of the type;
- `+`, `-`, `*`, `/`, `max`, `min` with a `Float64` on either side: a value of the type or a `Float64`, the wider of the two (`0.5f0 * 0.5` is a
  `Float64`, `big(0.5) * 0.5` a `BigFloat`); `==`, `<`, `<=` with a `Float64` on either side, a `Bool`.
The elementary functions (`exp`, `log`, `sin`) are none: a number has them or not (`Elementary`). `==` is IEEE's, a `Bool`; the order is
`isless`'s (`NaN` last). Laws: `isnan(a) == !(a == a)`; `eps(a) > zero(a)` where `a` is finite; no value is greater than
`typemax(a)` but `NaN`; `+` and `*` are commutative, not associative. Base's members: `Float16`, `Float32`, `Float64`,
`BigFloat`. A set of Base's.
"""
FloatLike

"""
    Elementary <: FloatLike

A float with the elementary functions (traits §10.6): `exp`, `expm1`, `log`, `log1p`, `log10`, `sin`, `cos`, `tanh`, each of the
member's type. `FloatLike` states what arithmetic, a root and an order determine; each of these is an algorithm of its own, which
a number has or has not (a fixed-point number has none). Code that calls one says so in its bound. Base's members: its floats. A
set of Base's, exported by the library's BaseTraits.
"""
Elementary

"""
    HasTLength{L}

A finite number of items, of the length type `L = lengthtype(Self)`: `length(c)::L`, expected in constant time
(traits §10.1). The member fixes `L`: code compiled for a member knows it exactly (`Int` for an `Array`). Base's
members at `HasTLength{Int}`: `AbstractArray`, `AbstractDict`, `AbstractSet`. A range of a wide integer type has its
element type as length: it is a member through `AbstractArray`, and its check fails at first use. A set of Base's,
exported by the library's BaseTraits.
"""
HasTLength

# the receiver's position: the first argument typed by the trait's name (`n::Int / a::FloatLike` has it second), else the first
function _receiver_position(args::Tuple, xname::Symbol)
    for i in 1:length(args)
        args[i][2] === xname && return i
    end
    return 1
end

# A parameterless trait of Base's (traits §10.6), as `@trait` makes one (lowering §2): its supertraits' memberships;
# its operations for the compiler (compiler §4.1), each entry with the positions it types `Self` (bit 0 the result, bit i
# the i-th argument, `Self` or `Type{Self}`), which the compiler reads at a stand-in and at a set's value (compiler §7.1;
# traits §10.6, §14.1); its contract as data for the library's checks; the kept forms' memberships and forwarding
# methods, each operation at its declared signature, `Self` the kept form at the receiver and the trait at every
# further argument, the operation called on the object. A kept form forwards no operation that types a second argument
# `Self` (traits §10.6: at a value known only by its trait `Self` is not the trait, so two boxes are two members), and
# none at the type (no object to open) or with a default (the default takes the kept form, a member). `ops`: `(name, f,
# args, result, forward[, default])`, `args` the arguments as `(name, type)`, the receiver first, each type `:Self`,
# `:TypeSelf` (`Type{Self}`), the trait's own name, a type of Base's or `:(Type{S})` of one; a result that names `Self` beside another type,
# `:(Union{Self, Float64})`, is stated in the member's variable, so that a stand-in keeps it; `forward` false where the kept forms forward the
# function as a family of sets (`isequal`, `typemax`), one method for both; `default` the default's method.
function _base_trait!(X::Type, supers::Tuple, ops::Tuple)
    xname = nameof(X)
    T = TypeVar(:T, X)
    ty(s) = (s === :Self || s === xname) ? X : s === :TypeSelf ? Type{T} : s isa Expr ? Type{getglobal(Base, s.args[2])} : getglobal(Base, s)
    for S in supers
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), X, S, Base, nothing, :self)
    end
    entries = Any[]
    cops = Any[]
    for op in ops
        name, f, args, result, forward = op
        default = length(op) >= 6 ? op[6] : nothing
        mark = result === :Self ? 1 : 0
        argtys = Any[]
        beside = result isa Expr                       # `Union{Self, S}`: the receiver's position is the member's variable too
        attype = beside
        rcv = _receiver_position(args, xname)
        for i in 1:length(args)
            an, at = args[i]
            (at === :Self || at === :TypeSelf || (i == rcv && at === xname)) && (mark |= 1 << i)
            at === :TypeSelf && (attype = true)
            push!(argtys, beside && mark & (1 << i) != 0 && at !== :TypeSelf ? T : ty(at))
        end
        sig = Tuple{Core.Typeof(f), argtys...}
        attype && (sig = UnionAll(T, sig))
        push!(entries, Core.svec(f, sig, beside ? Union{T, getglobal(Base, result.args[3])} : attype && result === :Self ? T : ty(result), default, mark))
        push!(cops, Core.svec(name, f, Core.svec(Any[Core.svec(an, at === :TypeSelf ? :(Type{Self}) : at) for (an, at) in args]...),
                              false, rcv, result, Core.svec(), default !== nothing))
    end
    ccall(:jl_set_contract_operations, Cvoid, (Any, Any), X, Core.svec(entries...))
    ccall(:jl_set_contract, Cvoid, (Any, Any), X,
          Core.svec(:trait_contract, Base, Core.svec(), Core.svec(), Core.svec(), Core.svec(Any[nameof(S) for S in supers]...),
                    Core.svec(cops...), Core.svec(), Core.svec(), Core.svec()))
    Z = TypeVar(:Z, X)
    for K in (Core.Dynamic, Core.Compiled)
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), UnionAll(Z, K{Z}), X, Base, :object, :field)
    end
    for (k, op) in enumerate(ops), K in (Core.Dynamic, Core.Compiled)
        name, f, args, result, forward = op
        forward || continue
        length(op) >= 6 && op[6] !== nothing && continue
        mark = (entries[k]::Core.SimpleVector)[5]::Int
        any(i -> mark & (1 << i) != 0, 2:length(args)) && continue      # a second argument typed `Self`
        any(a -> a[2] === :TypeSelf, args) && continue                  # an operation at the type
        fargs = Any[:(a::$K{<:$X})]
        cargs = Any[:(getfield(a, :object))]
        for i in 2:length(args)
            an, at = args[i]
            push!(fargs, :($an::$(ty(at))))
            push!(cargs, an)
        end
        fhead = f isa Type ? :(::Type{$f}) : :(::typeof($f))
        @eval function ($fhead)($(fargs...))
            $(Expr(:meta, :kept_forwarding))
            $f($(cargs...))
        end
    end
    nothing
end

_base_trait!(Additive, (), ((:+, +, ((:a, :Additive), (:b, :Self)), :Self, true),
                            (:-, -, ((:a, :Additive), (:b, :Self)), :Self, true),
                            (:-, -, ((:a, :Additive),), :Self, false),
                            (:zero, zero, ((:a, :Additive),), :Self, true),
                            (:zero, zero, ((:t, :TypeSelf),), :Self, true)))
Core.@latestworld
_base_trait!(Arithmetic, (Additive,), ((:*, *, ((:a, :Arithmetic), (:b, :Self)), :Self, true),
                                       (:one, one, ((:a, :Arithmetic),), :Self, true),
                                       (:one, one, ((:t, :TypeSelf),), :Self, true),
                                       (:oftype, oftype, ((:a, :Arithmetic), (:n, :Int)), :Self, true),
                                       (:convert, convert, ((:t, :TypeSelf), (:n, :Int)), :Self, false)))
Core.@latestworld
_base_trait!(Comparable, (), ((:isless, isless, ((:a, :Comparable), (:b, :Self)), :Bool, false),
                              (:isequal, isequal, ((:a, :Comparable), (:b, :Self)), :Bool, false)))
Core.@latestworld
# (no kept form's method of `Float64` here, as of each operation below that the library forwards)
_base_trait!(Floatable, (), ((:Float64, Float64, ((:a, :Floatable),), :Float64, false),
                             (:convert, convert, ((:t, :(Type{Float64})), (:a, :Floatable)), :Float64, false)))
Core.@latestworld
_base_trait!(Bounded, (), ((:typemin, typemin, ((:a, :Bounded),), :Self, true),
                           (:typemax, typemax, ((:a, :Bounded),), :Self, false),
                           (:typemin, typemin, ((:t, :TypeSelf),), :Self, true),
                           (:typemax, typemax, ((:t, :TypeSelf),), :Self, true)))
Core.@latestworld
# A number beside an `Int` (traits §10.6): `IntegerLike` and `FloatLike` state each operation with the `Int` on either side.
# (`IntegerLike`'s results are the trait's: `Int8(1) + 1` is an `Int`; `FloatLike`'s are the member's own type.) Neither
# set has a default that is a method at the set: plain code at an abstract number (`max(::Integer, ::Integer)`) would ask
# whether its arguments may be members, and each trait a package declares under the set would end that answer. A member
# that lacks an operation gets it at its own type, from the library's `@implement`.
# No kept form of either set has a method for a new operation here: the library defines them (`BaseTraits`), so that a program that
# loads none dispatches and infers over Base's own methods alone (`hasmethod(+, Tuple{Int, Any})` is a constant). `==` needs
# none: `Equatable`'s kept forms open at an `Int` on the other side, an `Equatable` too.
# (`==` beside an `Int` is stated, so that a member has it: Base's own at two types that no method compares is `===`, `false`.)
_with(S::Symbol, X::Symbol, fs, @nospecialize(result), forward::Bool = false) =
    ((op for f in fs for op in ((nameof(f), f, ((:a, X), (:n, S)), result, forward),
                                (nameof(f), f, ((:n, S), (:a, X)), result, false)))...,)
_with_int(X::Symbol, fs, result::Symbol, forward::Bool = false) = _with(:Int, X, fs, result, forward)
_base_trait!(IntegerLike, (Arithmetic, Equatable, Comparable, Floatable),
             (_with_int(:IntegerLike, (+, -, *), :IntegerLike, true)...,
              _with_int(:IntegerLike, (<, <=, ==), :Bool)...,
              (:<, <, ((:a, :IntegerLike), (:b, :Self)), :Bool, true),
              (:<=, <=, ((:a, :IntegerLike), (:b, :Self)), :Bool, true),
              (:abs, abs, ((:a, :IntegerLike),), :Self, false),
              (:iszero, iszero, ((:a, :IntegerLike),), :Bool, false),
              (:Int, Int, ((:a, :IntegerLike),), :Int, true),
              (:convert, convert, ((:t, :(Type{Int})), (:a, :IntegerLike)), :Int, false)))
Core.@latestworld
_base_trait!(FloatLike, (Arithmetic, Equatable, Comparable),
             ((:/, /, ((:a, :FloatLike), (:b, :Self)), :Self, true),
              _with_int(:FloatLike, (+, -, *), :Self)...,
              (:/, /, ((:a, :FloatLike), (:n, :Int)), :Self, false),
              (:/, /, ((:n, :Int), (:a, :FloatLike)), :Self, false),
              (:inv, inv, ((:a, :FloatLike),), :Self, false),
              (:<, <, ((:a, :FloatLike), (:b, :Self)), :Bool, true),
              (:<=, <=, ((:a, :FloatLike), (:b, :Self)), :Bool, true),
              _with_int(:FloatLike, (<, <=, ==), :Bool)...,
              (:iszero, iszero, ((:a, :FloatLike),), :Bool, false),
              (:isnan, isnan, ((:a, :FloatLike),), :Bool, true),
              (:isfinite, isfinite, ((:a, :FloatLike),), :Bool, false),
              (:isinf, isinf, ((:a, :FloatLike),), :Bool, false),
              (:eps, eps, ((:a, :FloatLike),), :Self, true),
              (:eps, eps, ((:t, :TypeSelf),), :Self, true),
              (:typemax, typemax, ((:a, :FloatLike),), :Self, false),
              (:typemax, typemax, ((:t, :TypeSelf),), :Self, true),
              (:abs, abs, ((:a, :FloatLike),), :Self, true),
              (:sign, sign, ((:a, :FloatLike),), :Self, false),
              (:sqrt, sqrt, ((:a, :FloatLike),), :Self, true),
              (:hypot, hypot, ((:a, :FloatLike), (:b, :Self)), :Self, true),
              (:float, float, ((:a, :FloatLike),), :Self, false),
              (:oftype, oftype, ((:a, :FloatLike), (:x, :Float64)), :Self, true),
              (:convert, convert, ((:t, :TypeSelf), (:x, :Float64)), :Self, false),
              # beside a `Float64` the wider of the two, which is one of them: `Float32` gives a `Float64`, `BigFloat` itself
              _with(:Float64, :FloatLike, (+, -, *, /, max, min), :(Union{Self, Float64}))...,
              _with(:Float64, :FloatLike, (<, <=, ==), :Bool)...,
              (:max, max, ((:a, :FloatLike), (:b, :Self)), :Self, true),
              (:min, min, ((:a, :FloatLike), (:b, :Self)), :Self, true),
              _with_int(:FloatLike, (max, min), :Self)...,
              (:clamp, clamp, ((:a, :FloatLike), (:lo, :Self), (:hi, :Self)), :Self, true,
               which(clamp, Tuple{Any, Any, Any})),
              (:abs2, abs2, ((:a, :FloatLike),), :Self, false),
              (:^, ^, ((:a, :FloatLike), (:n, :Int)), :Self, false)))
Core.@latestworld
_base_trait!(Elementary, (FloatLike,),
             (((nameof(f), f, ((:a, :Elementary),), :Self, false) for f in (exp, expm1, log, log1p, log10, sin, cos, tanh))...,))
Core.@latestworld
# `typemax` at a kept form of `Bounded` or `FloatLike`, one method for both (as `isequal` for `Equatable` and `Comparable`)
for K in (Core.Dynamic, Core.Compiled)
    @eval function typemax(a::$K{<:Union{Bounded, FloatLike}})
        $(Expr(:meta, :kept_forwarding))
        typemax(getfield(a, :object))
    end
end

# `HasTLength`'s operation for the compiler (compiler §4.1), and its contract as data for the library's checks
# (traits §5.10): `svec(:trait_contract, mod, params, bounds, inputs, supers, ops, fields, equations,
# concrete)`, each operation `svec(name, f, args, vararg, receiver, result, wherevars, hasdefault)`
let L = TypeVar(:L)
    ccall(:jl_set_contract_operations, Cvoid, (Any, Any), HasTLength,
          Core.svec(Core.svec(length, UnionAll(L, Tuple{typeof(length), HasTLength{L}}), L, nothing, 2)))
end
let op = Core.svec(:length, length, Core.svec(Core.svec(:c, :HasTLength)), false, 1, :L, Core.svec(), false)
    ccall(:jl_set_contract, Cvoid, (Any, Any), HasTLength,
          Core.svec(:trait_contract, Base, Core.svec(:L), Core.svec(nothing), Core.svec(), Core.svec(),
                    Core.svec(op), Core.svec(), Core.svec(Core.svec(:L, :(lengthtype(Self)))), Core.svec()))
end

# the kept forms' memberships (lowering §2): `Dynamic{Z}` and `Compiled{Z}` where `Z <: HasTLength{L}`, forwarding by
# `object`
let L = TypeVar(:L)
    Z = TypeVar(:Z, HasTLength{L})
    for K in (Core.Dynamic, Core.Compiled)
        ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), UnionAll(L, UnionAll(Z, K{Z})), HasTLength{L},
              Base, :object, :field)
    end
end
Core.@latestworld
for K in (Core.Dynamic, Core.Compiled)
    @eval function length(c::$K{<:HasTLength})
        $(Expr(:meta, :kept_forwarding))
        length(getfield(c, :object))
    end
end

# The kept forms' methods of the equation's function (lowering §2): at a box's type, the parameter's value at its
# trait instance, else `lengthtype`'s own answer; at a wrapper's, the object's own answer; at the values the same
@eval function _equation_value(f::F, ::Type{HasTLength{L}}) where {F, L}
    f === lengthtype && return L
    return NoEquation()
end
@eval function lengthtype(T::Type{Core.Dynamic{Z}}) where {Z}
    v = _equation_value(lengthtype, Z)
    return v isa NoEquation ? invoke(lengthtype, Tuple{Type}, T) : v
end
lengthtype(::Type{Core.Compiled{W}}) where {W} = lengthtype(W)
lengthtype(x::Core.Dynamic) = lengthtype(typeof(x))
lengthtype(x::Core.Compiled) = lengthtype(getfield(x, :object))

# Base's types' memberships (traits §10.1, §10.6): concrete types and closed families, never an open abstract type,
# whose membership would take every type anyone declares under it (`IntegerLike` refines `Equatable`, traits §10.4)
let ints = (uniontypes(BitInteger)..., BigInt), floats = (uniontypes(IEEEFloat)..., BigFloat)
    member(S, X) = ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), S, X, Base, nothing, :self)
    for T in ints
        member(T, IntegerLike)
        member(Rational{T}, Floatable)
    end
    member(Bool, Floatable)
    for T in floats
        member(T, Floatable)
        member(T, FloatLike)
        member(T, Elementary)
    end
    for T in uniontypes(BitInteger)
        member(T, Bounded)
    end
    # the types beside the numbers whose `isless` and `isequal` are Base's and keep the order's laws
    for T in (Bool, Char, String, SubString{String}, Symbol)
        member(T, Comparable)
    end
    # a rational of an integer: exact arithmetic (an overflow raises), a total order; no `eps`, so no `FloatLike`
    for T in ints
        member(Rational{T}, Arithmetic)
        member(Rational{T}, Comparable)
    end
    # a complex number of an integer, a float or a rational: arithmetic, no order (as `Equatable` takes them)
    for T in (ints..., floats..., (Rational{S} for S in ints)...)
        member(Complex{T}, Arithmetic)
    end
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
                    Core.svec(op), Core.svec(), Core.svec(), Core.svec()))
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
