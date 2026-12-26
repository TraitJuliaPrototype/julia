# This file is a part of Julia. License is MIT: https://julialang.org/license

# `Option{T}`, a value that may be missing, as a type of its own: the struct, `ismissing` and the comparisons with other
# values are in essentials.jl, beside `Missing`; here is the rest, after `declared.jl`, so that the results it declares to
# fully typed code stand beside the methods. (`Union{Missing, T}` is a set of two types: no value has it as its type, so
# a method over `Vector{T}` is not told that a cell may be missing. The cells of a `Vector{Option{T}}` have one type.)

@noinline _nothing_there(@nospecialize T) =
    throw(MissingException(LazyString("the value is missing (an empty Option{", T, "}). Ask `ismissing(x)` before `x[]`, or say what a missing one counts as: `coalesce(x, d)`")))

Option(x::T) where {T} = Option{T}(x)
Option{T}(x) where {T} = convert(Option{T}, x)
convert(::Type{Option{T}}, x::Option{T}) where {T} = x
# (one method: `x` may be a `T`, which may be an `Option` itself, or an `Option` of another type, whose value is converted)
convert(::Type{Option{T}}, x) where {T} =
    x isa Union{T,Missing} ? Option{T}(x) : x isa Option && ismissing(x) ? Option{T}(missing) :
    Option{T}(convert(T, x isa Option ? x.held : x)::T)

getindex(x::Option{T}) where {T} = (v = x.held; v === missing ? _nothing_there(T) : v)
coalesce(x::Option{T}, d::T) where {T} = (v = x.held; v === missing ? d : v)::T
coalesce(x::Option{T}, d::Option{T}) where {T} = x.held === missing ? d : x
coalesce(x::Option, ::Missing) = x.held
coalesce(x::Option{T}, d) where {T} = (v = x.held; v === missing ? convert(T, d)::T : v)
coalesce(x::Option, d, e, rest...) = coalesce(coalesce(x, d), e, rest...)
map(f, x::Option{T}) where {T} = (S = promote_op(f, T); v = x.held; Option{S}(v === missing ? v : f(v)))

# Equality is a `Bool`: two missing values are equal, and `missing` compares as the `Option` it would make (Base's own
# methods for `missing` are lifted). With any other value: `_option_equal`, by the fallback of `==`.
==(a::Option, b::Option) = _option_equal(a, b)
==(a::Option, ::Missing) = ismissing(a)
==(::Missing, b::Option) = ismissing(b)
isequal(a::Option, b::Option) = isequal(a.held, b.held)::Bool
isequal(a::Option, ::Missing) = ismissing(a)
isequal(::Missing, b::Option) = ismissing(b)
hash(x::Option, h::UInt) = hash(x.held, h)::UInt

# The order that sorts is total, a missing value last, as Julia sorts `missing`. A comparison is an `Option{Bool}`,
# missing where a value is: `_option_order`, by the fallbacks of `<` and `<=`, which `>` and `>=` ask.
isless(a::Option{T}, b::Option{T}) where {T} = (x = a.held; y = b.held; x !== missing && (y === missing || isless(x, y)::Bool))
for f in (:<, :<=)
    @eval $f(::Option, ::Missing) = Option{Bool}(missing)
    @eval $f(::Missing, ::Option) = Option{Bool}(missing)
end
# (Base's own `min` and `max` would answer by `isless`: a missing value the largest)
for f in (:min, :max)
    @eval $f(a::Option, b::Option) = throw(MethodError($f, (a, b)))
end

# Printed as its value or `missing` where the type is known (an array's element, a struct's field), with the type elsewhere
print(io::IO, x::Option) = (print(io, x.held); nothing)
function show(io::IO, x::Option{T}) where {T}
    inner = IOContext(io, :typeinfo => T)
    io_typeinfo(io) === Option{T} && return (show(inner, x.held); nothing)
    show(io, typeof(x.held) === T ? Option : Option{T})
    print(io, "(")
    show(inner, x.held)
    print(io, ")")
    return nothing
end
function _option_hint(io::IO, ex, argtypes, kwargs)
    any(T -> T isa Type && T <: Option, argtypes) || return
    print(io, "\nAn `Option` may be missing, so only `==`, `<`, `<=`, `>` and `>=` take one as they take its value. ",
          "Take the value out: `x[]`, `coalesce(x, d)`, `skipmissing(v)`; or `map(f, x)`.")
end
Experimental.register_error_hint(_option_hint, MethodError)

Broadcast.broadcastable(x::Option) = Ref(x)

"The cells of an array of `Option{T}` as plain code reads them, of `Union{Missing, T}`, without a copy."
struct _PlainCells{T,N,A<:AbstractArray{Option{T},N}} <: AbstractArray{Union{Missing,T},N}
    cells::A
end
size(u::_PlainCells) = size(u.cells)
axes(u::_PlainCells) = axes(u.cells)
IndexStyle(::Type{_PlainCells{T,N,A}}) where {T,N,A} = IndexStyle(A)::Union{IndexLinear,IndexCartesian}
@propagate_inbounds getindex(u::_PlainCells, i::Int...) = u.cells[i...].held
skipmissing(v::AbstractArray{Option{T},N}) where {T,N} = SkipMissing(_PlainCells{T,N,typeof(v)}(v))

# Sorted as what the cells hold: Julia sorts a `Union{Missing, T}` with its missing values apart, and numbers by their bits
function Sort._sort!(v::AbstractVector{Option{T}}, a::Sort.MissingOptimization, o::Sort.DirectOrdering, kw) where {T}
    held = similar(v, Union{Missing,T})
    copyto!(held, _PlainCells{T,1,typeof(v)}(v))
    scratch = Sort._sort!(held, a, o, kw)
    for i in eachindex(v, held)
        @inbounds v[i] = held[i]
    end
    return scratch
end
Sort._sort!(v::AbstractVector, a::Sort.MissingOptimization, o::Order.Perm{<:Sort.DirectOrdering,<:AbstractVector{Option{T}}}, kw) where {T} =
    Sort._sort!(v, a, Order.Perm(o.order, _PlainCells{T,1,typeof(o.data)}(o.data)), kw)

# What fully typed code is told: the memberships (an `Option` of what is equal, or ordered, is so itself), the results
for X in (Equatable, Comparable)
    local S = TypeVar(:S, X)
    ccall(:jl_declare_membership, Any, (Any, Any, Any, Any, Any), UnionAll(S, Option{S}), X, Base, nothing, :self)
end
Core.@latestworld
let T = TypeVar(:T)
    _declare_base(ismissing, (Any,),                    Bool,             (),   @__LINE__)
    _declare_base(getindex,  (Option{T},),              T,                (T,), @__LINE__)
    _declare_base(coalesce,  (Option{T}, T),            T,                (T,), @__LINE__)
    _declare_base(coalesce,  (Option{T}, Option{T}),    Option{T},        (T,), @__LINE__)
    _declare_base(coalesce,  (Option{T}, Missing),      Union{Missing,T}, (T,), @__LINE__)
    _declare_base(convert,   (Type{Option{T}}, T),      Option{T},        (T,), @__LINE__)
    _declare_base(convert,   (Type{Option{T}}, Missing), Option{T},       (T,), @__LINE__)
    for f in (<, <=, >, >=), (A, B) in ((Option{T}, Option{T}), (Option{T}, T), (T, Option{T}))
        _declare_base(f,     (A, B),                    Option{Bool},     (T,), @__LINE__)
    end
    _declare_base(Option,    (T,),                      Option{T},        (T,), @__LINE__)
end
