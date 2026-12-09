# This file is a part of Julia. License is MIT: https://julialang.org/license

# Patches to Base needed for trimming

@eval Core begin
    DomainError(@nospecialize(val), @nospecialize(msg::AbstractString)) = (@noinline; $(Expr(:new, :DomainError, :val, :msg)))
end

(f::Base.RedirectStdStream)(io::Core.CoreSTDOUT) = Base._redirect_io_global(io, f.unix_fd)

@eval Base begin
    depwarn(msg, funcsym; force::Bool=false) = nothing
    _assert_tostring(msg) = ""
    # the program makes its standard streams when it starts, as Julia does (`__init__`, compiler §7.6): the build's own
    # streams never reach it. A socket at a standard stream is a stream on its descriptor: a trimmed program's types are
    # final, and Base cannot name Sockets' `TCPSocket` there
    function init_stdio_socket(handle::Ptr{Cvoid})
        fd = Ref{OS_HANDLE}()
        ccall(:uv_fileno, Int32, (Ptr{Cvoid}, Ptr{OS_HANDLE}), handle, fd)
        @static if Sys.iswindows()
            return fdio(ccall(:_open_osfhandle, RawFD, (WindowsRawSocket, Int32), fd[], 0))
        else
            return fdio(cconvert(Cint, fd[]))
        end
    end
    wait_forever() = while true; wait(); end
    # Base's default `show` at the value's own type (the design's rule 21): the session compiles it once, at `Any`, and
    # reads each field as `Any` (`show_default`'s `inferencebarrier`), a call a build cannot resolve; the build compiles
    # it per type, each field read with its declared type, so a field's `show` is a call at that type
    show(io::IO, x) = show_default(io, x)
    show_default(io::IO, x) = _show_default_typed(io, x)
    function _show_default_typed(io::IO, x::T) where {T}
        show(io, T)
        print(io, '(')
        nf = fieldcount(T)
        if nf != 0 || sizeof(T) == 0
            if !show_circular(io, x)
                recur_io = IOContext(io, Pair{Symbol,Any}(:SHOWN_SET, x), Pair{Symbol,Any}(:typeinfo, Any))
                _show_fields_typed(io, recur_io, x)
            end
        else
            print(io, "0x")
            r = Ref(x)
            GC.@preserve r begin
                p = unsafe_convert(Ptr{Cvoid}, r)
                for i in (sizeof(T) - 1):-1:0
                    print(io, string(unsafe_load(convert(Ptr{UInt8}, p + i)), base = 16, pad = 2))
                end
            end
        end
        print(io, ')')
    end
    # the fields one by one, each at a constant index: its read is typed by the field's declared type
    @generated function _show_fields_typed(io::IO, recur_io::IO, x)
        n = fieldcount(x)
        ex = Expr(:block)
        for i in 1:n
            push!(ex.args, :(isdefined(x, $i) ? show(recur_io, getfield(x, $i)) : print(io, undef_ref_str)))
            i < n && push!(ex.args, :(print(io, ", ")))
        end
        push!(ex.args, nothing)
        return ex
    end
    # The `atexit` hooks kept as `Core.Callable`s (C-171): a closed build branches over the hooks the program registers,
    # each run at its own type (`_run_atexit_hook`, whose static parameter the hook binds), where Base's
    # `Vector{Union{Function, Type}}` leaves the call to dispatch. The program registers its hooks when it runs (Base's
    # `__init__`, its own code); the build process's own hooks stay in `atexit_hooks` and never run in the program. A
    # hook's error prints through `showerror_nostdio`, whatever its type.
    const atexit_hooks_typed = Core.Callable[]
    function atexit(f::Function)
        @lock _atexit_hooks_lock begin
            _atexit_hooks_finished && error("cannot register new atexit hook; already exiting.")
            pushfirst!(atexit_hooks_typed, f)
            return nothing
        end
    end
    function _atexit(exitcode::Cint)
        while true
            local f
            @lock _atexit_hooks_lock begin
                if isempty(atexit_hooks_typed)
                    global _atexit_hooks_finished = true
                    break
                end
                f = popfirst!(atexit_hooks_typed)
            end
            _run_atexit_hook(f, exitcode)
        end
    end
    function _run_atexit_hook(f::F, exitcode::Cint) where {F}
        try
            if hasmethod(f, Tuple{Cint})
                f(exitcode)
            else
                f()
            end
        catch ex
            showerror_nostdio(ex, "atexit hook threw an error")
        end
        return nothing
    end
    JuliaSyntax.enable_in_core!() = nothing
    init_active_project() = ACTIVE_PROJECT[] = nothing
    set_active_project(projfile::Union{AbstractString,Nothing}) = ACTIVE_PROJECT[] = projfile
    disable_library_threading() = nothing
    start_profile_listener() = nothing
    invokelatest_trimmed(f, args...; kwargs...) = f(args...; kwargs...)
    const invokelatest = invokelatest_trimmed
    function sprint(f::F, args::Vararg{Any,N}; context=nothing, sizehint::Integer=0) where {F<:Function,N}
        s = IOBuffer(sizehint=sizehint)
        if context isa Tuple
            f(IOContext(s, context...), args...)
        elseif context !== nothing
            f(IOContext(s, context), args...)
        else
            f(s, args...)
        end
        String(_unsafe_take!(s))
    end
    function show_typeish(io::IO, @nospecialize(T))
        if T isa Type
            show(io, T)
        elseif T isa TypeVar
            print(io, (T::TypeVar).name)
        else
            print(io, "?")
        end
    end
    function show(io::IO, T::Type)
        if T isa DataType
            print(io, T.name.name)
            if T !== T.name.wrapper && length(T.parameters) > 0
                print(io, "{")
                first = true
                for p in T.parameters
                    if !first
                        print(io, ", ")
                    end
                    first = false
                    if p isa Int
                        show(io, p)
                    elseif p isa Type
                        show(io, p)
                    elseif p isa Symbol
                        print(io, ":")
                        print(io, p)
                    elseif p isa TypeVar
                        print(io, p.name)
                    else
                        print(io, "?")
                    end
                end
                print(io, "}")
            end
        elseif T isa Union
            print(io, "Union{")
            show_typeish(io, T.a)
            print(io, ", ")
            show_typeish(io, T.b)
            print(io, "}")
        elseif T isa UnionAll
            print(io, T.body::Type)
            print(io, " where ")
            print(io, T.var.name)
        end
    end
    # these functions are not `--trim`-compatible if it resolves to a Varargs{...} specialization
    # and since it only has 1-argument methods this happens too often by default (just 2-3 args)
    setfield!(typeof(throw_boundserror).name, :max_args, Int32(5), :monotonic)
    setfield!(typeof(throw_eachindex_mismatch_indices).name, :max_args, Int32(5), :monotonic)
    setfield!(typeof(_throw_boundserror_indices).name, :max_args, Int32(5), :monotonic)
    setfield!(typeof(print).name, :max_args, Int32(10), :monotonic)
    setfield!(typeof(println).name, :max_args, Int32(10), :monotonic)
    setfield!(typeof(print_to_string).name, :max_args, Int32(10), :monotonic)

    # not `--trim`-compatible if these resolve to a Varargs{...} specialization, primarily
    # due to `Core._apply_iterate` having no dispatch-resolved form (#57830)
    setfield!(typeof(_cat).name, :max_args, Int32(10), :monotonic)
    setfield!(typeof(__cat).name, :max_args, Int32(10), :monotonic)
    setfield!(typeof(__cat_offset!).name, :max_args, Int32(10), :monotonic)
    setfield!(typeof(cat_size_shape).name, :max_args, Int32(10), :monotonic)
    setfield!(typeof(_cat_size_shape).name, :max_args, Int32(10), :monotonic)

    # vcat / hcat / hvcat / hvncat / cat all use this
    unwrap_val(dims) = dims
    unwrap_val(::Val{dims}) where dims = dims
    function _cat_t(dims, ::Type{T}, X::Vararg{AbstractArray,N}) where {T,N}
        @inline
        Ndims = maximum(map(ndims, X))
        catdims = ntuple(in(unwrap_val(dims)), Val(Ndims))
        shape = cat_size_shape(catdims, X...)
        A = cat_similar(X[1], T, shape)
        if count(!iszero, catdims)::Int > 1
            fill!(A, zero(T))
        end
        return __cat(A, shape, catdims, X...)
    end
end
# A trimmed program compiles nothing when it runs: it has no session store, and registers no hook to save one
@eval Base.SessionStore begin
    enabled() = false
end
# nor a `julia` to start: the temporary directories a program could not remove at its end stay where they are
@eval Base.Filesystem begin
    temp_cleanup_postprocess(cleanup_dirs) = nothing
end
@eval Base.Sys begin
    __init_build() = nothing # VersionNumber parsing is not supported yet
end
# Used for LinearAlgebre ldiv with SVD
for s in [:searchsortedfirst, :searchsortedlast, :searchsorted]
    @eval Base.Sort begin
        # identical to existing Base def. but specializes on `lt` / `by`
        $s(v::AbstractVector, x, o::Ordering) = $s(v,x,firstindex(v),lastindex(v),o)
        $s(v::AbstractVector, x;
            lt::T=isless, by::F=identity, rev::Union{Bool,Nothing}=nothing, order::Ordering=Forward) where {T,F} =
            $s(v,x,ord(lt,by,rev,order))
    end
end
@eval Base.GMP begin
    function __init__() # VersionNumber parsing is not supported yet
        try
            ccall((:__gmp_set_memory_functions, libgmp), Cvoid,
                (Ptr{Cvoid},Ptr{Cvoid},Ptr{Cvoid}),
                cglobal(:jl_gc_counted_malloc),
                cglobal(:jl_gc_counted_realloc_with_old_size),
                cglobal(:jl_gc_counted_free_with_size))
            ZERO.alloc, ZERO.size, ZERO.d = 0, 0, C_NULL
            ONE.alloc, ONE.size, ONE.d = 1, 1, pointer(_ONE)
        catch ex
            Base.showerror_nostdio(ex, "WARNING: Error during initialization of module GMP")
        end
        # This only works with a patched version of GMP, ignore otherwise
        try
            ccall((:__gmp_set_alloc_overflow_function, libgmp), Cvoid,
                (Ptr{Cvoid},),
                cglobal(:jl_throw_out_of_memory_error))
            ALLOC_OVERFLOW_FUNCTION[] = true
        catch ex
            # ErrorException("ccall: could not find function...")
            if typeof(ex) != ErrorException
                rethrow()
            end
        end
    end
end

@eval Base.CoreLogging begin
    # Disable logging (TypedCallable is required to support the existing dynamic
    # logger interface, but it's not implemented yet)
    @inline current_logger_for_env(std_level::LogLevel, group, _module) = nothing
end
