# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
The store across sessions (the design's facts §12, compiler §9). A session records the roots it compiles at
run time; at its exit their `precompile` statements are appended to a list per key (the packages their code
names); a detached writer compiles each list into an image for the builds it resolves; a later session loads
the image whose builds it has, after a package load, and Julia's validation of loaded code decides which of
its code is used. The list is the store, the image its cache.

- `JULIA_SESSION_STORE=1` records and uses the store, `0` neither; by default on under `--compile-by-facts=all`.
- [`SessionStore.info`](@ref), [`SessionStore.clear`](@ref), [`SessionStore.wait`](@ref).
"""
module SessionStore

using ..Base: PkgId, UUID, JLOptions, gethostname, module_build_id, moduleroot, is_root_module, in_sysimage,
    require_lock, assert_havelock, ocachefile_from_cachefile, isvalid_cache_header, parse_cache_header,
    isvalid_file_crc, isvalid_pkgimage_crc, check_clone_targets, maybe_loaded_precompile, EXT_PRIMED,
    create_expr_cache, Linking, _crc32c, CacheFlags, _cacheflag_to_uint8, julia_cmd, load_path, IdSet

# the roots the runtime appends while the store records (`jl_set_session_roots`)
const ROOTS = Core.CodeInstance[]
const STATE = Ref{Int8}(-1)                     # -1 undecided, 0 off, 1 on
const TAKEN = Set{String}()                     # the lists this session has decided on
const BEHIND = Set{String}()                    # the lists whose image this session found behind
const LISTS = Ref{Any}(nothing)                 # key => its packages, read once per session
const REQUIRES = Dict{PkgId,Vector{PkgId}}()    # a loaded package => the packages its image requires
const BUDGET = 5_000                            # statements a list keeps, the most costly first
const MAX_BYTES = Ref(512 * 2^20)               # the images' size
const G2_BIT = 0x10                             # the deep class (compiler §3.2)
const FACTS_BIT = 0x20                          # code compiled by facts (compiler §2.3)
const FORMAT = "session store 1"

facts_all() = JLOptions().compile_by_facts == 1

function enabled()
    s = STATE[]
    s >= 0 && return s == 1
    v = get(ENV, "JULIA_SESSION_STORE", "")
    o = JLOptions()
    on = ccall(:jl_generating_output, Cint, ()) == 0 && (v == "1" || (v == "" && facts_all())) &&
        o.use_pkgimages != 0 && o.use_compiled_modules != 0 && o.code_coverage == 0 && o.malloc_log == 0 &&
        o.compile_enabled == 1
    STATE[] = on ? 1 : 0
    return on
end

"The store's directory: the setting's own, as its package images (compiler §2.5)."
storedir() = joinpath(Base.DEPOT_PATH[1], "compiled",
    string("v", VERSION.major, ".", VERSION.minor, facts_all() ? "-facts" : ""), "sessionstore")

function init()
    # the state is the session's: what the image's build decided (the store off there) is not kept
    STATE[] = -1; LISTS[] = nothing
    empty!(ROOTS); empty!(TAKEN); empty!(BEHIND); empty!(REQUIRES); empty!(RECORD_MODULES)
    enabled() || return
    ccall(:jl_set_session_roots, Cvoid, (Any,), ROOTS)
    Base.atexit(save)
    nothing
end

# statements print relative to a module like the entry's: Base's exports bare, everything else by its module
module PrintContext end

h2ms(x::UInt16) = 1000 * Float64(reinterpret(Float16, x))

## what a root names ##

# the root modules a type names, at any depth; `false` where one has no name in another process
function modules_of!(acc::Set{Module}, @nospecialize(t), seen::IdSet{Any})
    t in seen && return true
    push!(seen, t)
    if t isa Union
        return modules_of!(acc, t.a, seen) && modules_of!(acc, t.b, seen)
    elseif t isa UnionAll
        return modules_of!(acc, t.var.ub, seen) && modules_of!(acc, t.body, seen)
    elseif t isa TypeVar
        return modules_of!(acc, t.ub, seen)
    elseif t isa Core.TypeofVararg
        return isdefined(t, :T) ? modules_of!(acc, t.T, seen) : true
    elseif t isa DataType
        push!(acc, moduleroot(t.name.module))
        for p in t.parameters
            if p isa Type || p isa TypeVar || p isa Core.TypeofVararg
                modules_of!(acc, p, seen) || return false
            elseif p isa Symbol || p isa Bool || p isa Char || p isa Nothing || p isa Integer || p isa AbstractFloat
                continue
            elseif p isa Tuple
                for q in p
                    (q isa Symbol || q isa Integer || q isa Bool || q isa Char) || return false
                end
            else
                return false          # a value with identity: no name in another process
            end
        end
    end
    return true
end

# the modules of the methods a CodeInstance's record names, at any depth (compiler §3.1): its callees and the
# signatures it looked up, so that a pirate or an extension the code selected is in the key (plan §2)
const RECORD_MODULES = IdDict{Core.CodeInstance,Set{Module}}()
function record_modules(ci::Core.CodeInstance, active::IdSet{Any})
    r = get(RECORD_MODULES, ci, nothing)
    r === nothing || return r
    acc = Set{Module}()
    ci in active && return acc                     # a cycle: its members' modules are added at its top
    push!(active, ci)
    if isdefined(ci, :edges)
        for e in ci.edges
            if e isa Core.CodeInstance
                m = Base.get_ci_mi(e).def
                m isa Method && push!(acc, moduleroot(m.module))
                union!(acc, record_modules(e, active))
            elseif e isa Core.MethodInstance
                m = e.def
                m isa Method && push!(acc, moduleroot(m.module))
            elseif e isa Method
                push!(acc, moduleroot(e.module))
            elseif e isa Type
                modules_of!(acc, e, IdSet{Any}())
            end
        end
    end
    delete!(active, ci)
    RECORD_MODULES[ci] = acc
    return acc
end

julia_own(m::Module) = m === Core || m === Base || in_sysimage(PkgId(m))
in_image(@nospecialize(x)) = ccall(:jl_object_in_image, Cint, (Any,), x) != 0

# the packages a loaded package's image requires (its header)
function image_requires(id::PkgId)
    r = get(REQUIRES, id, nothing)
    r === nothing || return r
    out = PkgId[]
    origin = get(Base.pkgorigins, id, nothing)
    path = origin === nothing ? nothing : origin.cachepath
    if path !== nothing && isfile(path)
        try
            io = open(path, "r")
            try
                if !iszero(isvalid_cache_header(io))
                    for (k, _) in parse_cache_header(io, path)[3]
                        push!(out, k)
                    end
                end
            finally
                close(io)
            end
        catch
        end
    end
    REQUIRES[id] = out
    return out
end

# The module a package is loaded as, or `nothing`. The packages that Julia loads for itself (`require_stdlib`: at a prompt
# those of the REPL, `Dates` among them) are in no table that a name is looked up in (`loaded_modules`), but a package that
# requires one takes it. So the complete list is asked too, whose last module is the one `require` would take.
function loaded_as(id::PkgId)
    m = get(Base.loaded_modules, id, nothing)
    m === nothing || return m
    ms = get(Base.loaded_precompiles, id, nothing)
    return ms === nothing || isempty(ms) ? nothing : last(ms)
end

# the packages by which another process finds a module that is not Julia's own: its package, or an extension's parent and
# triggers; `nothing` where it has no name there
function named_by(m::Module)
    (is_root_module(m) && in_image(m)) || return nothing
    id = PkgId(m)
    (id.uuid !== nothing && loaded_as(id) === m) || return nothing
    ids = get(EXT_PRIMED, id, nothing)
    ids === nothing && return PkgId[id]
    return all(id -> loaded_as(id) !== nothing, ids) ? ids : nothing
end

# the key's packages, or `nothing` where a module has no name in another process
function packages_of(mods::Set{Module})
    ids = Set{PkgId}()
    for m in mods
        m === Main && return nothing                # the session's own code
        julia_own(m) && continue
        by = named_by(m)
        by === nothing && return nothing
        union!(ids, by)
    end
    # a package that another package of the key requires adds nothing: its build is fixed by the other's image
    req = Set{PkgId}()
    for id in ids
        union!(req, image_requires(id))
    end
    return sort!([id for id in ids if !(id in req)]; by = id -> string(id.uuid))
end

# the method's policy as `precompile` gives it in the writer (compiler §2.3)
function replay_facts(m::Method)
    p = ccall(:jl_method_policy, Cint, (Any,), m)
    p == 1 && return true                  # JL_POLICY_FACTS
    p == 2 && return facts_all()           # JL_POLICY_CALLER: the setting's default reaches a compile request
    return false
end

"A CodeInstance's statement and key, or `nothing` where it cannot be recorded (the plan's §2)."
function recordable(ci::Core.CodeInstance)
    ci.owner === nothing || return nothing
    ci.max_world == typemax(UInt) || return nothing
    in_image(ci) && return nothing                       # an image's instance: the writer would keep nothing (PE-32)
    flags = ci.flags
    (flags & G2_BIT) != 0 || return nothing
    ci.invoke == C_NULL && return nothing
    mi = Base.get_ci_mi(ci)
    m = mi.def
    m isa Method || return nothing
    m.is_for_opaque_closure && return nothing
    ((flags & FACTS_BIT) != 0) == replay_facts(m) || return nothing
    sig = mi.specTypes
    Base.has_free_typevars(sig) && return nothing
    # `precompile` names it back: the lookup it uses returns this instance
    ccall(:jl_get_compile_hint_specialization, Any, (Any, Csize_t, Cint), sig, Base.get_world_counter(), 0) === mi ||
        return nothing
    mods = Set{Module}((moduleroot(m.module),))
    modules_of!(mods, sig, IdSet{Any}()) || return nothing
    union!(mods, record_modules(ci, IdSet{Any}()))
    pkgs = packages_of(mods)
    pkgs === nothing && return nothing
    stmt = "precompile(" * sprint(show, sig; context = :module => PrintContext) * ")"
    occursin('\n', stmt) && return nothing
    cost = Float64(reinterpret(Float16, ci.time_infer_self)) * 1000 + h2ms(ci.time_compile)
    return pkgs, stmt, cost
end

# a root, or its frontier: the first instances below it, through its record, that can be recorded (plan §2)
function collect!(out::Dict{String,Tuple{Vector{PkgId},Dict{String,Float64}}}, ci::Core.CodeInstance, seen::IdSet{Any})
    ci in seen && return
    push!(seen, ci)
    r = try recordable(ci) catch; nothing end
    if r !== nothing
        pkgs, stmt, cost = r
        k = listkey(pkgs)
        d = get!(() -> (pkgs, Dict{String,Float64}()), out, k)[2]
        d[stmt] = max(get(d, stmt, 0.0), cost)
        return
    end
    (in_image(ci) || ci.max_world != typemax(UInt) || !isdefined(ci, :edges)) && return   # an image holds what is below
    for e in ci.edges
        e isa Core.CodeInstance && collect!(out, e, seen)
    end
end

## keys and names ##

flagtext() = string("flags ", _cacheflag_to_uint8(CacheFlags()), " facts ", facts_all())

function hex16(text::String)
    a = _crc32c(text); b = _crc32c(text, a ⊻ 0x5bd1e995)
    return string(a, base = 16, pad = 8) * string(b, base = 16, pad = 8)
end

"A list's key: its packages, no build id; the setting is the directory, the flags in the text."
listkey(pkgs::Vector{PkgId}) = hex16(string(FORMAT, "\n", flagtext(), "\n", join((string(p.uuid, " ", p.name) for p in pkgs), "\n")))

cpu_target() = something(get(ENV, "JULIA_CPU_TARGET", nothing), unsafe_string(JLOptions().cpu_target))

"An image's name: its list and the builds of its packages, the system image and the CPU target."
function buildsname(key::String, pkgs::Vector{PkgId})
    b = String[string(module_build_id(Base), base = 16), cpu_target()]
    for p in pkgs
        m = loaded_as(p)
        m === nothing && return nothing
        push!(b, string(module_build_id(m), base = 16))
    end
    return key * "-" * hex16(join(b, "\n"))
end

## at exit ##

function save()
    enabled() || return
    ccall(:jl_set_session_roots, Cvoid, (Any,), nothing)       # unset first, then read (plan §3.1)
    out = Dict{String,Tuple{Vector{PkgId},Dict{String,Float64}}}()
    seen = IdSet{Any}()
    for ci in ROOTS
        collect!(out, ci, seen)
    end
    keys = Set{String}(BEHIND)
    dir = storedir()
    try
        isempty(out) && isempty(keys) && return
        mkpath(dir)
        for (k, (pkgs, stmts)) in out
            kf = joinpath(dir, k * ".keys")
            isfile(kf) || atomic_write(kf, string(FORMAT, "\n", join((string(p.uuid, " ", p.name) for p in pkgs), "\n"), "\n"))
            sigs = joinpath(dir, k * ".sigs")
            have = isfile(sigs) ? Set(statement.(readlines(sigs))) : Set{String}()
            new = [string(round(c; digits = 2), "\t", s) for (s, c) in stmts if !(s in have)]
            isempty(new) && continue
            atomic_write(joinpath(dir, string(k, ".new.", getpid(), "-", string(rand(UInt32), base = 16))),
                         join(new, "\n") * "\n")
            push!(keys, k)
        end
        isempty(keys) || start_writer(dir, sort!(collect(keys)))
    catch err
        @debug "SessionStore: the session's roots were not saved" exception = err
    end
    nothing
end

statement(line::AbstractString) = (i = findfirst('\t', line); i === nothing ? String(line) : String(line[i+1:end]))

function atomic_write(path::String, s::String)
    tmp = string(path, ".tmp.", getpid(), "-", string(rand(UInt32), base = 16))
    open(tmp, "w") do io
        write(io, s)
    end
    chmod(tmp, 0o600)
    Base.Filesystem.rename(tmp, path)
end

function start_writer(dir::String, keys::Vector{String})
    env = copy(ENV)
    env["JULIA_SESSION_STORE"] = "0"
    env["JULIA_LOAD_PATH"] = join(load_path(), Sys.iswindows() ? ';' : ':')
    env["JULIA_DEPOT_PATH"] = join(Base.DEPOT_PATH, Sys.iswindows() ? ';' : ':')
    delete!(env, "JULIA_PROJECT")
    cmd = `$(julia_cmd()) --startup-file=no --history-file=no -e "Base.SessionStore.write_lists(ARGS)" $dir $(join(keys, ','))`
    log = joinpath(dir, "writer.log")
    pending = joinpath(dir, string("writer.pending.", getpid()))
    touch(pending)
    cmd = `$cmd $pending`
    run(pipeline(detach(setenv(cmd, env)); stdin = devnull, stdout = log, stderr = log, append = true); wait = false)
    nothing
end

## the writer ##

const FILEWATCHING = PkgId(UUID("7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"), "FileWatching")

"Run `f` under the pidfile `path`, or return `false` where another process holds it."
function trylock(f, path::String)
    FW = Base.require(FILEWATCHING)
    @invokelatest(lives(FW.Pidfile, path)) && return false
    # (its holder touches the file each half of `stale_age`. A killed writer's goes after a minute on its own host, where the
    # process is asked for; on another host after five without a touch)
    return @invokelatest FW.Pidfile.trymkpidlock(f, path; stale_age = LOCK_STALE)
end
const LOCK_STALE = 60
# whether a process of this host holds the pidfile, also one too busy to touch it (after an hour the number may be another's)
function lives(P::Module, path::String)
    pid, host, age = P.parse_pidfile(path)
    return host == gethostname() && age < 3600 && P.isvalidpid(host, pid)
end

function write_lists(args::Vector{String})
    dir, keys, pending = args[1], split(args[2], ','), args[3]
    try
        write_lists(dir, String.(keys))
    finally
        rm(pending; force = true)
    end
end
function write_lists(dir::String, keys::Vector{String})
    r = trylock(joinpath(dir, "writer.pid")) do
        for key in keys
            trylock(joinpath(dir, key * ".pid")) do
                try
                    write_list(dir, key)
                catch err
                    println(stderr, "SessionStore: list ", key, ": ", sprint(showerror, err))
                end
            end
        end
        prune(dir)
        true
    end
    r === false && println(stderr, "SessionStore: another writer runs; the lists stay behind")
    nothing
end

function read_keys(path::String)
    ls = readlines(path)
    (isempty(ls) || ls[1] != FORMAT) && return nothing
    pkgs = PkgId[]
    for l in ls[2:end]
        isempty(l) && continue
        u, n = split(l, ' ')
        push!(pkgs, PkgId(UUID(u), String(n)))
    end
    return pkgs
end

# fold the sessions' appends into the list, under the list's lock: unique, the most costly first within the budget
function fold!(dir::String, key::String)
    sigs = joinpath(dir, key * ".sigs")
    cost = Dict{String,Float64}()
    files = filter(f -> startswith(f, key * ".new."), readdir(dir))
    for f in vcat(isfile(sigs) ? [key * ".sigs"] : String[], files)
        for l in readlines(joinpath(dir, f))
            i = findfirst('\t', l)
            i === nothing && continue
            c = something(tryparse(Float64, l[1:i-1]), 0.0)
            s = String(l[i+1:end])
            cost[s] = max(get(cost, s, 0.0), c)
        end
    end
    kept = sort!(collect(cost); by = x -> -x[2])
    length(kept) > BUDGET && resize!(kept, BUDGET)
    atomic_write(sigs, join((string(c, "\t", s) for (s, c) in kept), "\n") * "\n")
    for f in files
        rm(joinpath(dir, f); force = true)
    end
    return [s for (s, _) in kept]
end

# the entry's source: a binding for every root module the statements name, then the statements
function entry_source(name::String, pkgs::Vector{PkgId}, stmts::Vector{String})
    io = IOBuffer()
    println(io, "module ", name)
    bound = Set{String}([name])
    for id in pkgs
        haskey(EXT_PRIMED, id) && continue
        Base.is_valid_identifier(id.name) || continue
        push!(bound, id.name)
        println(io, "const ", id.name, " = Base.require(Base.PkgId(Base.UUID(\"", id.uuid, "\"), ", repr(id.name), "))")
    end
    # every other root module now loaded in the writer: the packages' dependencies, their extensions, the
    # standard libraries the statements name by module
    alltext = join(stmts, "\n")
    for (id, m) in Base.loaded_modules
        (id.name in bound || m === Main || m === Core || m === Base) && continue
        Base.is_valid_identifier(id.name) || continue
        occursin(string(id.name, "."), alltext) || continue
        push!(bound, id.name)
        println(io, "const ", id.name, " = Base.root_module(", Base._pkg_str(id), ")")
    end
    println(io, "const __statements = ", repr(stmts))
    println(io, """
        let compiled = 0, refused = 0, failed = 0
            for s in __statements
                try
                    Core.eval(@__MODULE__, Meta.parse(s)) === true ? (compiled += 1) : (refused += 1)
                catch
                    failed += 1
                end
            end
            println(stderr, "SessionStore: ", nameof(@__MODULE__), ": ", compiled, " statements compiled, ",
                    refused, " refused by precompile, ", failed, " failed")
        end
        end""")
    return String(take!(io))
end

# (`source`: what makes the entry's source; the checks' store of the trait library writes lists of its own)
function write_list(dir::String, key::String; source = entry_source)
    pkgs = read_keys(joinpath(dir, key * ".keys"))
    pkgs === nothing && return
    stmts = fold!(dir, key)
    isempty(stmts) && return
    for id in pkgs                                  # the writer loads the key's packages: their builds are its
        Base.require(id)
    end
    base = buildsname(key, pkgs)
    base === nothing && return
    digest = hex16(join(stmts, "\n"))
    built = joinpath(dir, base * ".built")
    if isfile(built) && isfile(joinpath(dir, base * ".ji")) && readline(built) == digest
        return                                      # not behind for these builds
    end
    name = "__SessionStore_" * key
    pkg = PkgId(storeuuid(key), name)
    src = joinpath(dir, base * ".jl")
    atomic_write(src, source(name, pkgs, stmts))
    concrete = Pair{PkgId,UInt128}[]
    for id in pkgs
        push!(concrete, id => module_build_id(Base.loaded_modules[id]))
    end
    tmp, io = mktemp(dir); close(io)
    tmp_o, io = mktemp(dir); close(io)
    tmp_so, io = mktemp(dir); close(io)
    t0 = time()
    try
        p = create_expr_cache(pkg, src, tmp, tmp_o, concrete, `--compiled-modules=strict`, CacheFlags(), stderr, stderr)
        if !success(p)
            println(stderr, "SessionStore: list ", key, " failed to compile")
            return
        end
        Linking.link_image(tmp_o, tmp_so)
        crc_so = open(_crc32c, tmp_so, "r")
        local required
        open(tmp, "r+") do f
            iszero(isvalid_cache_header(f)) && error("incompatible header in ", tmp)
            required = parse_cache_header(f, tmp)[3]
            seekend(f); write(f, crc_so)
            seekstart(f); write(f, _crc32c(f))
        end
        so = joinpath(dir, base * "." * Base.Libc.Libdl.dlext)
        Base.Filesystem.rename(tmp_so, so)
        Base.Filesystem.rename(tmp, joinpath(dir, base * ".ji"))
        atomic_write(built, string(digest, "\n", join((string(k.uuid, " ", k.name, " ", string(b, base = 16))
                                                      for (k, b) in required if k.uuid !== nothing), "\n"), "\n"))
        println(stderr, "SessionStore: list ", key, " (", join((p.name for p in pkgs), ", "), "): image written in ",
                round(time() - t0; digits = 1), " s, ", length(stmts), " statements")
    finally
        rm(tmp; force = true); rm(tmp_o; force = true); rm(tmp_so; force = true)
    end
    nothing
end

storeuuid(key::String) = UUID((parse(UInt128, key; base = 16) << 64) | 0x5e55_5e55_5e55_5e55)

# the images' size capped: the least recently loaded go first
function prune(dir::String)
    jis = filter(f -> endswith(f, ".ji"), readdir(dir))
    sz(f) = filesize(joinpath(dir, f)) + filesize(joinpath(dir, ocachefile_from_cachefile(f)))
    total = sum(sz, jis; init = 0)
    total <= MAX_BYTES[] && return
    for f in sort(jis; by = f -> mtime(joinpath(dir, f)))
        total <= MAX_BYTES[] && break
        total -= sz(f)
        b = chopsuffix(f, ".ji")
        for ext in (".ji", "." * Base.Libc.Libdl.dlext, ".built", ".jl")
            rm(joinpath(dir, b * ext); force = true)
        end
    end
end

## loading ##

function lists()
    l = LISTS[]
    l === nothing || return l::Dict{String,Vector{PkgId}}
    d = Dict{String,Vector{PkgId}}()
    dir = storedir()
    if isdir(dir)
        for f in readdir(dir)
            endswith(f, ".keys") || continue
            k = chopsuffix(f, ".keys")
            p = try read_keys(joinpath(dir, f)) catch; nothing end
            p === nothing || (d[k] = p)
        end
    end
    LISTS[] = d
    return d
end

"After a package load (`run_package_callbacks`), under `require_lock`: load the image of every list whose packages are all loaded."
function after_load()
    enabled() || return
    ccall(:jl_generating_output, Cint, ()) == 0 || return        # never where an image is written (plan §3.5)
    assert_havelock(require_lock)
    dir = storedir()
    for (key, pkgs) in lists()
        key in TAKEN && continue
        all(id -> loaded_as(id) !== nothing, pkgs) || continue
        push!(TAKEN, key)                                        # taken under the lock, before the load
        try
            load_list(dir, key, pkgs) || push!(BEHIND, key)
        catch err
            push!(BEHIND, key)
            err isa InterruptException && rethrow()
            @debug "SessionStore: list $key not loaded" exception = err
        end
    end
end

# (`loaded` takes each module of the image, where it was loaded)
function load_list(dir::String, key::String, pkgs::Vector{PkgId}, @nospecialize(loaded = nothing))
    base = buildsname(key, pkgs)
    base === nothing && return false
    path = joinpath(dir, base * ".ji")
    ocache = ocachefile_from_cachefile(path)
    built = joinpath(dir, base * ".built")
    (isfile(path) && isfile(ocache) && isfile(built)) || return false
    # the sidecar: the requirements the image's header has, all loaded at their builds?
    bl = readlines(built)
    for l in bl[2:end]
        isempty(l) && continue
        u, n, b = split(l, ' ')
        maybe_loaded_precompile(PkgId(UUID(u), String(n)), parse(UInt128, b; base = 16)) === nothing && return false
    end
    sigs = joinpath(dir, key * ".sigs")
    uptodate = isfile(sigs) && bl[1] == hex16(join(statement.(readlines(sigs)), "\n"))
    local depmodnames, clone_targets
    io = open(path, "r")
    try
        iszero(isvalid_cache_header(io)) && return false
        _, _, depmodnames, _, _, clone_targets, _ = parse_cache_header(io, path)
        isvalid_pkgimage_crc(io, ocache) || return false
        isvalid_file_crc(io) || return false
    finally
        close(io)
    end
    check_clone_targets(clone_targets) === nothing || return false
    depmods = Vector{Any}(undef, length(depmodnames))
    for (i, (modkey, build_id)) in enumerate(depmodnames)
        m = maybe_loaded_precompile(modkey, build_id)            # loads nothing
        m === nothing && return false
        depmods[i] = m
    end
    name = "__SessionStore_" * key
    unlock(require_lock)
    Base.sigatomic_begin()     # an interrupt is held until the code has its backedges, as at a package's image (loading.jl)
    sv = try
        ccall(:jl_restore_package_image_from_file, Any, (Cstring, Any, Cint, Cstring, Cint),
              ocache, depmods, false, name, false)
    finally
        lock(require_lock)
    end
    sv isa Exception && (Base.sigatomic_end(); return false)
    Base.Compiler.@zone "CC: INSERT_BACKEDGES" begin
        Base.ReinferUtils.insert_backedges_typeinf((sv::Core.SimpleVector)[3]::Vector{Any})
    end
    Base.sigatomic_end()
    loaded === nothing || foreach(loaded, (sv::Core.SimpleVector)[1]::Vector{Any})
    try touch(path) catch end                                    # the least recently loaded go first (prune)
    return uptodate
end

## for the user ##

"""
    SessionStore.info(io = stdout)

The lists of the store of the current setting: per list its packages, its statements, and its images.
"""
function info(io::IO = stdout)
    dir = storedir()
    println(io, "session store ", dir, enabled() ? "" : " (off in this session)")
    isdir(dir) || return
    files = readdir(dir)
    for (k, pkgs) in sort!(collect(lists()); by = first)
        n = isfile(joinpath(dir, k * ".sigs")) ? countlines(joinpath(dir, k * ".sigs")) : 0
        imgs = filter(f -> startswith(f, k * "-") && endswith(f, ".ji"), files)
        sz = sum(f -> filesize(joinpath(dir, f)) + filesize(joinpath(dir, ocachefile_from_cachefile(f))), imgs; init = 0)
        println(io, "  ", k, k in TAKEN ? (k in BEHIND ? " (behind)" : " (loaded)") : "", ": ", n, " statements, ",
                length(imgs), " image(s), ", round(sz / 2^20; digits = 1), " MB; ",
                isempty(pkgs) ? "Julia" : join((p.name for p in pkgs), ", "))
    end
end

"""
    SessionStore.clear()

Remove the store of the current setting.
"""
clear() = (rm(storedir(); force = true, recursive = true); LISTS[] = nothing; nothing)

"""
    SessionStore.wait(; timeout = 600)

Wait for a running writer of this depot's store to finish.
"""
function wait(; timeout::Real = 600)
    dir = storedir()
    busy() = isdir(dir) && any(f -> f == "writer.pid" ||
        (startswith(f, "writer.pending.") && time() - mtime(joinpath(dir, f)) < 3600), readdir(dir))
    t0 = time()
    while busy() && time() - t0 < timeout
        sleep(0.2)
    end
    return !busy()
end

# the store's own code is in the system images, so that no session compiles it at its exit or first load
precompile(init, ())
precompile(save, ())
precompile(after_load, ())
precompile(collect!, (Dict{String,Tuple{Vector{PkgId},Dict{String,Float64}}}, Core.CodeInstance, IdSet{Any}))
precompile(start_writer, (String, Vector{String}))

end # module SessionStore
