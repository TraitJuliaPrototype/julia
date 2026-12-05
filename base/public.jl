# This file is a part of Julia. License is MIT: https://julialang.org/license

public
# Modules
    Checked,
    Filesystem,
    Order,
    ScopedValues,
    Sort,

# Types
    AbstractLock,
    AbstractOneTo,
    AbstractPipe,
    AsyncCondition,
    CodeUnits,
    Event,
    Fix,
    Fix1,
    Fix2,
    Generator,
    ImmutableDict,
    OneTo,
    Pairs,
    LogRange,
    UUID,

# Semaphores
    Semaphore,
    acquire,
    @acquire,
    release,

# arrays
    has_offset_axes,
    require_one_based_indexing,
    memoryindex,

# collections
    IteratorEltype,
    IteratorSize,
    to_index,
    vect,
    isdone,
    front,
    rest,
    split_rest,
    tail,
    checked_length,
    elsize,

# Loading
    DL_LOAD_PATH,
    load_path,
    active_project,
    active_manifest,

# Reflection and introspection
    get_extension,
    isambiguous,
    isexpr,
    isidentifier,
    issingletontype,
    identify_package,
    locate_package,
    moduleroot,
    jit_total_bytes,
    summarysize,
    isexported,
    ispublic,
    remove_linenums!,

# AST handling
    IR,
    isa_ast_node,
    quoted,

# Operators
    operator_associativity,
    operator_precedence,
    isbinaryoperator,
    isoperator,
    isunaryoperator,

# Integer math
    uabs,
    mul_hi,

# C interface
    cconvert,
    unsafe_convert,

# Error handling
    exit_on_sigint,
    windowserror,

# Macros
    @assume_effects,
    @constprop,
    @locals,
    @propagate_inbounds,

# External processes
    shell_escape,
    shell_split,
    shell_escape_posixly,
    shell_escape_csh,
    shell_escape_wincmd,
    escape_microsoft_c_args,

# Strings
    escape_raw_string,

# IO
    # types
    BufferStream,
    IOServer,
    OS_HANDLE,
    PipeEndpoint,
    TTY,
    # functions
    reseteof,
    link_pipe!,
    dup,
    showarg,

# filesystem operations
    rename,

# misc
    notnothing,
    runtests,
    text_colors,
    depwarn,
    donotdelete

# Internals that packages extend: Base takes methods of its other internal functions from Julia only
# (facts §3, owner-only functions); these stay open to every package.
public
    add_sum, alignment, arg_gen, ArithmeticStyle, array_summary, axes1, copymutable, dataids,
    decompose, deepcopy_internal, dotgetproperty, emptymutable, ensure_indexable, ensureroom,
    exponent_bias, exponent_bits, exponent_half, exponent_mask, exponent_one, _findin,
    GenericIOBuffer, _getindex, hastypemax, include, indexed_iterate, inds2string, lessrational,
    literal_pow, mapfoldl_impl, mapfoldr_impl, _mapreduce, mapreduce_impl, _maybe_reshape,
    maybeview, mightalias, mul12, mul_prod, nbitslen, _nextfloat, oct, oneto, OrderStyle,
    print_matrix_row, _range, rdims, reducedim_init, reduced_index, reduced_indices, reduce_empty,
    reduce_first, replace_in_print_matrix, rtoldefault, _setindex!, setindex, showindices,
    significand_bits, significand_mask, sign_mask, Slice, to_shape, twiceprecision, typed_hcat,
    typed_hvcat, typed_hvncat, typed_vcat, typeinfo_implicit, uinttype, unaliascopy,
    unitrange_last, _unsafe_getindex, unsafe_indices, unsafe_setindex!, __unsafe_string!,
    unsafe_view
