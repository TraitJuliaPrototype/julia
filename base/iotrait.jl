# This file is a part of Julia. License is MIT: https://julialang.org/license

# `IO`'s contract (traits §9b; compiler §7.1, §7.5). `IO` is Julia's closed abstract type, and a
# method typed `io::IO` is compiled per stream type. At a value typed `IO` (a field, an element, an
# argument declared `@nospecialize`), an operation's call branches over the candidates.

# The operations, each Base's method at `::IO`, with its declared result (compiler §7.5; traits §10.4): the
# result Base's streams return, `write` of a byte an `Int`, `read` of one a `UInt8`, `unsafe_write` an `Int` or
# (Core's streams, `Filesystem.File`) a `UInt`, `unsafe_read` `nothing`. `base/declared.jl` declares the same
# signatures on the functions, where every method is checked against them; a fully typed caller asserts them. The
# others' results are `Any`: a property's value (`get`) is typed by its accessor.
let ops = Any[]
    for (f, sig, rt) in Any[
            (write,        Tuple{IO, UInt8},              Int),
            (unsafe_write, Tuple{IO, Ptr{UInt8}, UInt},   Union{Int, UInt}),
            (read,         Tuple{IO, Type{UInt8}},        UInt8),
            (unsafe_read,  Tuple{IO, Ptr{UInt8}, UInt},   Nothing),
            (flush,        Tuple{IO},                     Any),
            (lock,         Tuple{IO},                     Any),
            (unlock,       Tuple{IO},                     Any),
            (get,          Tuple{IO, Any, Any},           Any),
            (haskey,       Tuple{IO, Any},                Any)]
        m = which(f, sig)
        m.sig === Tuple{typeof(f), sig.parameters...} || error("IO's operation $f: Base's method at ::IO is $m")
        ccall(:jl_method_set_declared_result, Cvoid, (Any, Any, Cint), m, rt, 1)
        push!(ops, m)
    end
    # the split's candidates (compiler §7.2), in this order: at a value typed `IO`, an operation
    # branches over these with direct calls, and goes through the table past them (§7.3)
    ccall(:jl_declare_contract, Cvoid, (Any, Any, Any), IO, Core.svec(ops...),
          Core.svec(IOBuffer, IOStream, TTY, PipeEndpoint))
end
