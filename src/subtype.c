// This file is a part of Julia. License is MIT: https://julialang.org/license

/*
  subtyping predicate

  Uses the algorithm described in section 4.2.2 of https://github.com/JeffBezanson/phdthesis/
  This code adds the following features to the core algorithm:

  - Type variables can be restricted to range over only concrete types.
    This is done by returning false if such a variable's lower bound is not concrete.
  - Diagonal rule: a type variable is concrete if it occurs more than once in
    covariant position, and never in invariant position. This sounds like a syntactic
    property, but actually isn't since it depends on which occurrences of a type
    variable the algorithm actually uses.
  - Unconstrained type vars (Bottom<:T<:Any) can match non-type values.
  - Vararg types have an int-valued length parameter N (in `Vararg{T,N}`).
  - Type{T}<:S if isa(T,S). Existing code assumes this, but it's not strictly
    correct since a type can equal `T` without having the same representation.
  - Free type variables are tolerated. This can hopefully be removed after a
    deprecation period.
*/
#include <stdlib.h>
#include <string.h>
#ifdef _OS_WINDOWS_
#include <malloc.h>
#endif
#include "julia.h"
#include "julia_internal.h"
#include "julia_assert.h"

#ifdef __cplusplus
extern "C" {
#endif

// stack of bits to keep track of which combination of Union components we are
// looking at (0 for Union.a, 1 for Union.b). forall_exists_subtype and
// exists_subtype loop over all combinations by updating a binary count in
// this structure.
// Union type decision points are discovered while the algorithm works.
// If a new Union decision is encountered, the `more` flag is set to tell
// the forall/exists loop to grow the stack.

typedef struct jl_bits_stack_t {
    uint32_t data[16];
    struct jl_bits_stack_t *next;
} jl_bits_stack_t;

typedef struct {
    int16_t depth;
    int16_t more;
    int16_t used;
    jl_bits_stack_t stack;
} jl_unionstate_t;

typedef struct {
    int16_t depth;
    int16_t more;
    int16_t used;
    uint8_t *stack;
} jl_saved_unionstate_t;

// Linked list storing the type variable environment. A new jl_varbinding_t
// is pushed for each UnionAll type we encounter. `lb` and `ub` are updated
// during the computation.
// Most of the complexity is due to the "diagonal rule", requiring us to
// identify which type vars range over only concrete types.
typedef struct jl_varbinding_t {
    jl_tvar_t *var; // store NULL to "delete" this from env (temporarily)
    jl_value_t *JL_NONNULL lb;
    jl_value_t *JL_NONNULL ub;
    int8_t existential; // whether this variable should be treated as existential
    int8_t occurs_inv;  // occurs in invariant position
    int8_t occurs_cov;  // # of occurrences in covariant position
    int8_t concrete;    // 1 if another variable has a constraint forcing this one to be concrete
    int8_t max_offset;  // record the maximum positive offset of the variable (up to 32)
                        // max_offset < 0 if this variable occurs outside VarargNum.
    // constraintkind: in covariant position, we try three different ways to compute var ∩ type:
    // let ub = var.ub ∩ type
    // 0 - var.ub <: type ? var : ub
    // 1 - var.ub = ub; return var
    // 2 - var.lb = lb; return ub
    int8_t constraintkind;
    int8_t intvalued; // intvalued: must be integer-valued; i.e. occurs as N in Vararg{_,N}
    int8_t limited;
    int8_t intersected; // whether this variable has been intersected
    int16_t depth0;         // # of invariant constructors nested around the UnionAll type for this var
    // array of typevars that our bounds depend on, whose UnionAlls need to be
    // moved outside ours.
    jl_array_t *innervars;
    struct jl_varbinding_t *prev;
    jl_datatype_t *given; // the type whose making met the bounds for its value (meets_by_making); asked at any other place
} jl_varbinding_t;

typedef struct jl_ivarbinding_t {
    jl_tvar_t **var;
    jl_value_t **lb;
    jl_value_t **ub;
    jl_varbinding_t *root;
    struct jl_ivarbinding_t *next;
} jl_ivarbinding_t;

// subtype algorithm state
typedef struct jl_stenv_t {
    // N.B.: varbindings are created on the stack and rooted there
    jl_varbinding_t *vars;    // type variable environment
    jl_unionstate_t Lunions;  // union state for unions on the left of A <: B
    jl_unionstate_t Runions;  // union state for unions on the right
    // N.B.: envout is gc-rooted
    jl_value_t **envout;      // for passing caller the computed bounds of right-side variables
    int envsz;                // length of envout
    int envidx;               // current index in envout
    int invdepth;             // current number of invariant constructors we're nested in
    int ignore_free;          // treat free vars as black boxes; used during intersection
    int intersection;         // true iff subtype is being called from intersection
    int emptiness_only;       // true iff intersection only needs to test for emptiness
    int triangular;           // when intersecting Ref{X} with Ref{<:Y}
    // Used to represent the length difference between 2 vararg.
    // intersect(X, Y) ==> X = Y + Loffset
    int Loffset;
    // inside the equality of an invariant parameter (compiler §4.5): a membership adds subtype answers,
    // never type equalities, so no entry is consulted there; a variable's bound is a subtype question
    // and is asked with entries (subtype_ccheck, intersect_var)
    int noentry;
    // the invariant depth at which the outermost such equality began: a variable bound inside it (its depth0 at
    // least this) is part of the equality, and its bounds are compared with no entry either
    int noentry_depth;
    // meeting an entry's instance with the set asked about (intersect_membership): the member is in the
    // set only where the entry's instance meets it parameter by parameter, so two instances of one set
    // that differ in an input do not meet there as two sets do (compiler §4.9)
    int entryinst;
    // while a variable is compared with a parameter of a type whose making asked an open set: that type, and the
    // parameter's place (made_bound)
    jl_datatype_t *made;
    size_t made_at;
    jl_datatype_t *giving; // while a bound that this type gives is compared: what else it gave holds there
} jl_stenv_t;

// state manipulation utilities

// look up a type variable in an environment
#ifdef __clang_gcanalyzer__
static jl_varbinding_t *lookup(jl_stenv_t *e, jl_tvar_t *v) JL_GLOBALLY_ROOTED JL_NOTSAFEPOINT;
#else
static jl_varbinding_t *lookup(jl_stenv_t *e, jl_tvar_t *v) JL_GLOBALLY_ROOTED JL_NOTSAFEPOINT
{
    jl_varbinding_t *b = e->vars;
    while (b != NULL) {
        if (b->var == v) return b;
        b = b->prev;
    }
    return b;
}
#endif

// union-stack tools

static int statestack_get(jl_unionstate_t *st, int i) JL_NOTSAFEPOINT
{
    assert(i >= 0 && i < 32767); // limited by the depth bit.
    // get the `i`th bit in an array of 32-bit words
    jl_bits_stack_t *stack = &st->stack;
    while (i >= sizeof(stack->data) * 8) {
        // We should have set this bit.
        assert(stack->next);
        stack = stack->next;
        i -= sizeof(stack->data) * 8;
    }
    return (stack->data[i>>5] & (1u<<(i&31))) != 0;
}

static void statestack_set(jl_unionstate_t *st, int i, int val) JL_NOTSAFEPOINT
{
    assert(i >= 0 && i < 32767); // limited by the depth bit.
    jl_bits_stack_t *stack = &st->stack;
    while (i >= sizeof(stack->data) * 8) {
        if (__unlikely(stack->next == NULL)) {
            stack->next = (jl_bits_stack_t *)malloc(sizeof(jl_bits_stack_t));
            stack->next->next = NULL;
        }
        stack = stack->next;
        i -= sizeof(stack->data) * 8;
    }
    if (val)
        stack->data[i>>5] |= (1u<<(i&31));
    else
        stack->data[i>>5] &= ~(1u<<(i&31));
}

#define has_next_union_state(e, R) ((((R) ? &(e)->Runions : &(e)->Lunions)->more) != 0)

static int next_union_state(jl_stenv_t *e, int8_t R) JL_NOTSAFEPOINT
{
    jl_unionstate_t *state = R ? &e->Runions : &e->Lunions;
    if (state->more == 0)
        return 0;
    // reset `used` and let `pick_union_decision` clean the stack.
    state->used = state->more;
    statestack_set(state, state->used - 1, 1);
    return 1;
}

static int pick_union_decision(jl_stenv_t *e, int8_t R) JL_NOTSAFEPOINT
{
    jl_unionstate_t *state = R ? &e->Runions : &e->Lunions;
    if (state->depth >= state->used) {
        statestack_set(state, state->used, 0);
        state->used++;
    }
    int ui = statestack_get(state, state->depth);
    state->depth++;
    if (ui == 0)
        state->more = state->depth; // memorize that this was the deepest available choice
    return ui;
}

static jl_value_t *pick_union_element(jl_value_t *u JL_PROPAGATES_ROOT, jl_stenv_t *e, int8_t R) JL_NOTSAFEPOINT
{
    do {
        if (pick_union_decision(e, R))
            u = ((jl_uniontype_t*)u)->b;
        else
            u = ((jl_uniontype_t*)u)->a;
    } while (jl_is_uniontype(u));
    return u;
}

#define push_unionstate(saved, src)                                  \
    do {                                                             \
        (saved)->depth = (src)->depth;                               \
        (saved)->more = (src)->more;                                 \
        (saved)->used = (src)->used;                                 \
        jl_bits_stack_t *srcstack = &(src)->stack;                   \
        int pushbits = ((saved)->used+7)/8;                          \
        (saved)->stack = (uint8_t *)alloca(pushbits);                \
        for (int n = 0; n < pushbits; n += sizeof(srcstack->data)) { \
            assert(srcstack != NULL);                                \
            int rest = pushbits - n;                                 \
            if (rest > sizeof(srcstack->data))                       \
                rest = sizeof(srcstack->data);                       \
            memcpy(&(saved)->stack[n], &srcstack->data, rest);       \
            srcstack = srcstack->next;                               \
        }                                                            \
    } while (0);

#define pop_unionstate(dst, saved)                                  \
    do {                                                            \
        (dst)->depth = (saved)->depth;                              \
        (dst)->more = (saved)->more;                                \
        (dst)->used = (saved)->used;                                \
        jl_bits_stack_t *dststack = &(dst)->stack;                  \
        int popbits = ((saved)->used+7)/8;                          \
        for (int n = 0; n < popbits; n += sizeof(dststack->data)) { \
            assert(dststack != NULL);                               \
            int rest = popbits - n;                                 \
            if (rest > sizeof(dststack->data))                      \
                rest = sizeof(dststack->data);                      \
            memcpy(&dststack->data, &(saved)->stack[n], rest);      \
            dststack = dststack->next;                              \
        }                                                           \
    } while (0);

static int current_env_length(jl_stenv_t *e)
{
    jl_varbinding_t *v = e->vars;
    int len = 0;
    while (v) {
        len++;
        v = v->prev;
    }
    return len;
}

typedef struct {
    int8_t *buf;
    int rdepth;
    int8_t _space[24]; // == 8 * 3
    jl_gcframe_t gcframe;
    jl_value_t *roots[24]; // == 8 * 3
} jl_savedenv_t;

static void re_save_env(jl_stenv_t *e, jl_savedenv_t *se, int root)
{
    jl_value_t **roots = NULL;
    int nroots = 0;
    if (root) {
        if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
            jl_svec_t *sv = (jl_svec_t*)se->roots[0];
            assert(jl_is_svec(sv));
            roots = jl_svec_data(sv);
            nroots = jl_svec_len(sv);
        }
        else {
            roots = se->roots;
            nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
        }
    }
    jl_varbinding_t *v = e->vars;
    int i = 0, j = 0;
    while (v != NULL) {
        if (root) {
            roots[i++] = v->lb;
            roots[i++] = v->ub;
            roots[i++] = (jl_value_t*)v->innervars;
        }
        se->buf[j++] = v->occurs_inv;
        se->buf[j++] = v->occurs_cov;
        se->buf[j++] = v->max_offset;
        v = v->prev;
    }
    assert(i == nroots); (void)nroots;
    se->rdepth = e->Runions.depth;
}

static void alloc_env(jl_stenv_t *e, jl_savedenv_t *se, int root)
{
    jl_task_t *ct = jl_current_task;
    int len = current_env_length(e);
    se->gcframe.nroots = 0;
    se->gcframe.prev = NULL;
    se->roots[0] = NULL;
    if (len > 8) {
        if (root) {
            se->gcframe.nroots = JL_GC_ENCODE_PUSHARGS(1);
            se->gcframe.prev = ct->gcstack;
            ct->gcstack = &se->gcframe;
            jl_svec_t *sv = jl_alloc_svec(len * 3);
            se->roots[0] = (jl_value_t*)sv;
        }
    }
    else {
        if (root && len) {
            for (int i = 0; i < len * 3; i++)
                se->roots[i] = NULL;
            se->gcframe.nroots = JL_GC_ENCODE_PUSHARGS(len * 3);
            se->gcframe.prev = ct->gcstack;
            ct->gcstack = &se->gcframe;
        }
    }
    se->buf = (len > 8 ? (int8_t*)malloc_s(len * 3) : se->_space);
#ifdef __clang_gcanalyzer__
    memset(se->buf, 0, len * 3);
#endif
}

static void save_env(jl_stenv_t *e, jl_savedenv_t *se, int root)
{
    alloc_env(e, se, root);
    re_save_env(e, se, root);
}

static void free_env(jl_savedenv_t *se) JL_NOTSAFEPOINT
{
    if (se->gcframe.nroots) {
        assert(jl_current_task->gcstack == &se->gcframe);
        JL_GC_POP();
    }
    if (se->buf != se->_space)
        free(se->buf);
    se->buf = NULL;
}

static void free_stenv(jl_stenv_t *e) JL_NOTSAFEPOINT
{
    for (int R = 0; R < 2; R++) {
        jl_bits_stack_t *temp = R ? e->Runions.stack.next : e->Lunions.stack.next;
        while (temp != NULL) {
            jl_bits_stack_t *next = temp->next;
            free(temp);
            temp = next;
        }
    }
}

static void restore_env(jl_stenv_t *e, jl_savedenv_t *se, int root) JL_NOTSAFEPOINT
{
    jl_value_t *JL_NONNULL *roots = NULL;
    int nroots = 0;
    if (root) {
        if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
            jl_svec_t *sv = (jl_svec_t*)se->roots[0];
            assert(jl_is_svec(sv));
            roots = jl_svec_data(sv);
            nroots = jl_svec_len(sv);
        }
        else {
            roots = se->roots;
            nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
        }
    }
    jl_varbinding_t *v = e->vars;
    int i = 0, j = 0;
    while (v != NULL) {
        if (root) {
            v->lb = roots[i++];
            v->ub = roots[i++];
            v->innervars = (jl_array_t*)roots[i++];
        }
        v->occurs_inv = se->buf[j++];
        v->occurs_cov = se->buf[j++];
        v->max_offset = se->buf[j++];
        v = v->prev;
    }
    assert(i == nroots); (void)nroots;
    e->Runions.depth = se->rdepth;
    if (e->envout && e->envidx < e->envsz)
        memset(&e->envout[e->envidx], 0, (e->envsz - e->envidx)*sizeof(void*));
}

#define flip_offset(e) ((e)->Loffset *= -1)

// type utilities

// quickly test that two types are identical
static int obviously_egal(jl_value_t *a, jl_value_t *b) JL_NOTSAFEPOINT
{
    if (a == (jl_value_t*)jl_typeofbottom_type->super)
        a = (jl_value_t*)jl_typeofbottom_type; // supertype(typeof(Union{})) is equal to, although distinct from, itself
    if (b == (jl_value_t*)jl_typeofbottom_type->super)
        b = (jl_value_t*)jl_typeofbottom_type; // supertype(typeof(Union{})) is equal to, although distinct from, itself
    if (a == b) return 1;
    if (jl_typeof(a) != jl_typeof(b)) return 0;
    if (jl_is_datatype(a)) {
        jl_datatype_t *ad = (jl_datatype_t*)a;
        jl_datatype_t *bd = (jl_datatype_t*)b;
        if (ad->name != bd->name) return 0;
        if (ad->isconcretetype || bd->isconcretetype) return 0;
        size_t i, np = jl_nparams(ad);
        if (np != jl_nparams(bd)) return 0;
        for (i = 0; i < np; i++) {
            if (!obviously_egal(jl_tparam(ad,i), jl_tparam(bd,i)))
                return 0;
        }
        return 1;
    }
    if (jl_is_uniontype(a)) {
        return obviously_egal(((jl_uniontype_t*)a)->a, ((jl_uniontype_t*)b)->a) &&
            obviously_egal(((jl_uniontype_t*)a)->b, ((jl_uniontype_t*)b)->b);
    }
    if (jl_is_unionall(a)) {
        return ((jl_unionall_t*)a)->var == ((jl_unionall_t*)b)->var &&
            obviously_egal(((jl_unionall_t*)a)->body, ((jl_unionall_t*)b)->body);
    }
    if (jl_is_vararg(a)) {
        jl_vararg_t *vma = (jl_vararg_t *)a;
        jl_vararg_t *vmb = (jl_vararg_t *)b;
        return obviously_egal(jl_unwrap_vararg(vma), jl_unwrap_vararg(vmb)) &&
            ((!vma->N && !vmb->N) || (vma->N && vmb->N && obviously_egal(vma->N, vmb->N)));
    }
    if (jl_is_typevar(a)) return 0;
    return !jl_is_type(a) && jl_egal(a,b);
}

static int obviously_unequal(jl_value_t *a, jl_value_t *b)
{
    if (a == (jl_value_t*)jl_typeofbottom_type->super)
        a = (jl_value_t*)jl_typeofbottom_type; // supertype(typeof(Union{})) is equal to, although distinct from, itself
    if (b == (jl_value_t*)jl_typeofbottom_type->super)
        b = (jl_value_t*)jl_typeofbottom_type; // supertype(typeof(Union{})) is equal to, although distinct from, itself
    if (a == b)
        return 0;
    if (jl_is_unionall(a))
        a = jl_unwrap_unionall(a);
    if (jl_is_unionall(b))
        b = jl_unwrap_unionall(b);
    if (jl_is_datatype(a)) {
        if (b == jl_bottom_type)
            return 1;
        if (jl_is_datatype(b)) {
            jl_datatype_t *ad = (jl_datatype_t*)a;
            jl_datatype_t *bd = (jl_datatype_t*)b;
            if (a == (jl_value_t*)jl_typeofbottom_type && bd->name == jl_type_typename)
                return obviously_unequal(jl_bottom_type, jl_tparam(bd, 0));
            if (ad->name == jl_type_typename && b == (jl_value_t*)jl_typeofbottom_type)
                return obviously_unequal(jl_tparam(ad, 0), jl_bottom_type);
            if (ad->name != bd->name)
                return 1;
            int istuple = (ad->name == jl_tuple_typename);
            if (jl_type_equality_is_identity(a, b))
                return 1;
            size_t i, np;
            if (istuple) {
                size_t na = jl_nparams(ad), nb = jl_nparams(bd);
                if (jl_is_va_tuple(ad)) {
                    na -= 1;
                    if (jl_is_va_tuple(bd))
                        nb -= 1;
                }
                else if (jl_is_va_tuple(bd)) {
                    nb -= 1;
                }
                else if (na != nb) {
                    return 1;
                }
                np = na < nb ? na : nb;
            }
            else {
                np = jl_nparams(ad);
                if (np != jl_nparams(bd))
                    return 1;
            }
            for (i = 0; i < np; i++) {
                if (obviously_unequal(jl_tparam(ad, i), jl_tparam(bd, i)))
                    return 1;
            }
        }
    }
    else if (a == jl_bottom_type && jl_is_datatype(b)) {
        return 1;
    }
    if (jl_is_typevar(a) && jl_is_typevar(b) && obviously_unequal(((jl_tvar_t*)a)->ub, ((jl_tvar_t*)b)->ub))
        return 1;
    if (jl_is_long(a)) {
        if (jl_is_long(b) && jl_unbox_long(a) != jl_unbox_long(b))
            return 1;
    }
    else if (jl_is_long(b)) {
        return 1;
    }
    if ((jl_is_symbol(a) || jl_is_symbol(b)) && a != b)
        return 1;
    return 0;
}

int jl_obviously_unequal(jl_value_t *a, jl_value_t *b)
{
    return obviously_unequal(a, b);
}

static int in_union(jl_value_t *u, jl_value_t *x) JL_NOTSAFEPOINT
{
    if (u == x) return 1;
    if (!jl_is_uniontype(u)) return 0;
    return in_union(((jl_uniontype_t*)u)->a, x) || in_union(((jl_uniontype_t*)u)->b, x);
}

static int obviously_in_union(jl_value_t *u, jl_value_t *x)
{
    jl_value_t *a = NULL, *b = NULL;
    if (jl_is_uniontype(x)) {
        a = ((jl_uniontype_t*)x)->a;
        b = ((jl_uniontype_t*)x)->b;
        JL_GC_PUSH2(&a, &b);
        int res = obviously_in_union(u, a) && obviously_in_union(u, b);
        JL_GC_POP();
        return res;
    }
    if (jl_is_uniontype(u)) {
        a = ((jl_uniontype_t*)u)->a;
        b = ((jl_uniontype_t*)u)->b;
        JL_GC_PUSH2(&a, &b);
        int res = obviously_in_union(a, x) || obviously_in_union(b, x);
        JL_GC_POP();
        return res;
    }
    return obviously_egal(u, x);
}

static int membership_may_reach(jl_datatype_t *x, jl_typename_t *yname);

static int entry_live(jl_membership_t *en, size_t world) JL_NOTSAFEPOINT;
static int entry_for_value(jl_membership_t *en) JL_NOTSAFEPOINT;
static size_t jl_membership_world(void) JL_NOTSAFEPOINT;

// whether the set `yname`, or a set that joins it, has an entry for a type value live in `world`
// (the entries at each set, datatype.c). Sets have no cycles (compiler §4.4).
static int set_takes_type_values(jl_typename_t *yname, size_t world) JL_NOTSAFEPOINT
{
    jl_genericmemory_t *index = jl_set_entries;
    jl_array_t *list = index == NULL ? NULL : (jl_array_t*)jl_eqtable_get(index, (jl_value_t*)yname, NULL);
    for (size_t i = 0; list != NULL && i < jl_array_nrows(list); i++) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i);
        if (en == NULL || !entry_live(en, world))
            continue;
        if (entry_for_value(en))
            return 1;
        jl_value_t *mu = jl_unwrap_unionall(en->member);
        if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->open_set &&
            set_takes_type_values(((jl_datatype_t*)mu)->name, world))
            return 1;
    }
    return 0;
}

// whether the open set `cname` takes some values of a kind of type object in `world`: a set with an entry
// for a type value, its own or that of a set that joins it (§4.10)
static int set_meets_kinds(jl_typename_t *cname, size_t world) JL_NOTSAFEPOINT
{
    return cname->open_set && set_takes_type_values(cname, world);
}

// whether `k` is a kind of type object and the open set `c` takes some of its values
static int kind_meets_set(jl_datatype_t *k, jl_datatype_t *c) JL_NOTSAFEPOINT
{
    if (!(k == jl_datatype_type || k == jl_unionall_type || k == jl_uniontype_type ||
          (k->name == jl_type_typename && jl_has_free_typevars((jl_value_t*)k))))
        return 0;
    return set_meets_kinds(c->name, jl_membership_world());
}

// the same at an explicit world, for the cell of a kind (datatype.c, compiler §5.6)
int jl_set_meets_kinds(jl_typename_t *cname, size_t world) JL_NOTSAFEPOINT
{
    return set_meets_kinds(cname, world);
}

int obviously_disjoint(jl_value_t *a, jl_value_t *b, int specificity)
{
    if (a == b || a == (jl_value_t*)jl_any_type || b == (jl_value_t*)jl_any_type)
        return 0;
    if (specificity && a == (jl_value_t*)jl_typeofbottom_type)
        return 0;
    if (jl_is_concrete_type(a) && jl_is_concrete_type(b) && jl_type_equality_is_identity(a, b))
        return 1;
    if (jl_is_unionall(a)) a = jl_unwrap_unionall(a);
    if (jl_is_unionall(b)) b = jl_unwrap_unionall(b);
    if (jl_is_all_type(a) || jl_is_all_type(b))
        return 0; // an intersection meets what each component meets (compiler §4.9)
    if (jl_is_uniontype(a))
        return obviously_disjoint(((jl_uniontype_t *)a)->a, b, specificity) &&
               obviously_disjoint(((jl_uniontype_t *)a)->b, b, specificity);
    if (jl_is_uniontype(b))
        return obviously_disjoint(a, ((jl_uniontype_t *)b)->a, specificity) &&
               obviously_disjoint(a, ((jl_uniontype_t *)b)->b, specificity);
    if (jl_is_datatype(a) && jl_is_datatype(b)) {
        jl_datatype_t *ad = (jl_datatype_t*)a, *bd = (jl_datatype_t*)b;
        if (ad->name != bd->name) {
            jl_datatype_t *temp = ad;
            while (temp != jl_any_type && temp->name != bd->name)
                temp = temp->super;
            if (temp == jl_any_type) {
                temp = bd;
                while (temp != jl_any_type && temp->name != ad->name)
                    temp = temp->super;
                if (temp == jl_any_type) {
                    // a membership can relate a pair the chains do not (compiler §4.5): not
                    // obviously disjoint, unless one side is a concrete type no entry of whose
                    // chain can reach the other, a set (subtyping's fast path for a non-member)
                    // A kind of type object (DataType, UnionAll, Union) meets a set that takes a type
                    // value (§4.10)
                    if (kind_meets_set(ad, bd) || kind_meets_set(bd, ad))
                        return 0;
                    if (bd->name->open_set)
                        return !specificity && !ad->name->open_set && jl_is_concrete_type((jl_value_t*)ad) &&
                               !membership_may_reach(ad, bd->name);
                    if (ad->name->open_set)
                        return !specificity && jl_is_concrete_type((jl_value_t*)bd) &&
                               !membership_may_reach(bd, ad->name);
                    return 1;
                }
                bd = temp;
            }
            else {
                ad = temp;
            }
            if (specificity) {
                // account for declared subtypes taking priority (issue #21710)
                return 0;
            }
        }
        int istuple = (ad->name == jl_tuple_typename);
        // two instances of a set with inputs may share a member at different input values (compiler §4.9)
        if (ad->name->open_set && ad->name->input_params != 0)
            return 0;
        size_t np;
        if (istuple) {
            size_t na = jl_nparams(ad), nb = jl_nparams(bd);
            if (jl_is_va_tuple(ad)) {
                na -= 1;
                if (jl_is_va_tuple(bd))
                    nb -= 1;
            }
            else if (jl_is_va_tuple(bd)) {
                nb -= 1;
            }
            else if (!specificity && na != nb) {
                // note: some disjoint types (e.g. tuples of different lengths) can be more specific
                return 1;
            }
            np = na < nb ? na : nb;
        }
        else {
            np = jl_nparams(ad);
        }
        size_t i;
        for (i = 0; i < np; i++) {
            jl_value_t *ai = jl_tparam(ad, i);
            jl_value_t *bi = jl_tparam(bd, i);
            if (jl_is_typevar(ai) || jl_is_typevar(bi))
                continue; // it's possible that Union{} is in this intersection
            if (jl_is_type(ai)) {
                if (jl_is_type(bi)) {
                    if (istuple && (ai == jl_bottom_type || bi == jl_bottom_type))
                        ; // TODO: this can return 1 if and when Tuple{Union{}} === Union{}
                    else if (obviously_disjoint(ai, bi, specificity))
                        return 1;
                }
                else if (ai != (jl_value_t*)jl_any_type) {
                    return 1;
                }
            }
            else if (jl_is_type(bi)) {
                if (bi != (jl_value_t*)jl_any_type)
                    return 1;
            }
            else if (!jl_egal(ai, bi)) {
                return 1;
            }
        }
    }
    else if (a == jl_bottom_type || b == jl_bottom_type) {
        return 1;
    }
    return 0;
}

jl_value_t *simple_union(jl_value_t *a, jl_value_t *b);
// compute a least upper bound of `a` and `b`
static jl_value_t *simple_join(jl_value_t *a, jl_value_t *b)
{
    if (a == jl_bottom_type || b == (jl_value_t*)jl_any_type || obviously_egal(a, b))
        return b;
    if (b == jl_bottom_type || a == (jl_value_t*)jl_any_type)
        return a;
    if (!(jl_is_type(a) || jl_is_typevar(a)) || !(jl_is_type(b) || jl_is_typevar(b)))
        return (jl_value_t*)jl_any_type;
    if (jl_is_kind(a) && jl_is_type_type(b) && jl_typeof(jl_tparam0(b)) == a)
        return a;
    if (jl_is_kind(b) && jl_is_type_type(a) && jl_typeof(jl_tparam0(a)) == b)
        return b;
    if (jl_is_typevar(a) && obviously_egal(b, ((jl_tvar_t*)a)->lb))
        return a;
    if (jl_is_typevar(b) && obviously_egal(a, ((jl_tvar_t*)b)->lb))
        return b;
    return simple_union(a, b);
}

jl_value_t *simple_intersect(jl_value_t *a, jl_value_t *b, int overesi);
// Compute a greatest lower bound of `a` and `b`
// For the subtype path, we need to over-estimate this by returning `b` in many cases.
// But for `merge_env`, we'd better under-estimate and return a `Union{}`
static jl_value_t *simple_meet(jl_value_t *a, jl_value_t *b, int overesi)
{
    if (a == (jl_value_t*)jl_any_type || b == jl_bottom_type || obviously_egal(a,b))
        return b;
    if (b == (jl_value_t*)jl_any_type || a == jl_bottom_type)
        return a;
    if (!(jl_is_type(a) || jl_is_typevar(a)) || !(jl_is_type(b) || jl_is_typevar(b)))
        return jl_bottom_type;
    if (jl_is_kind(a) && jl_is_type_type(b) && jl_typeof(jl_tparam0(b)) == a)
        return b;
    if (jl_is_kind(b) && jl_is_type_type(a) && jl_typeof(jl_tparam0(a)) == b)
        return a;
    if (jl_is_typevar(a) && obviously_egal(b, ((jl_tvar_t*)a)->ub))
        return a;
    if (jl_is_typevar(b) && obviously_egal(a, ((jl_tvar_t*)b)->ub))
        return b;
    return simple_intersect(a, b, overesi);
}

// main subtyping algorithm

static int subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param);

static int local_forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param, int limit_slow);

static int is_leaf_typevar(jl_tvar_t *v) JL_NOTSAFEPOINT;

static int subtype_noentry(jl_value_t *x, jl_value_t *y);
// a question asked afresh from inside the walk keeps the walk's rule for membership entries: none
// inside an invariant parameter's equality (compiler §4.5)
static int subtype_fresh(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    return e->noentry ? subtype_noentry(x, y) : jl_subtype(x, y);
}

// Check whether env (variable bounds & diagonality) changed compared to saved env.
static int env_unchanged(jl_stenv_t *e, jl_savedenv_t *se) JL_NOTSAFEPOINT
{
    jl_value_t **roots = NULL;
    if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
        jl_svec_t *sv = (jl_svec_t*)se->roots[0];
        assert(jl_is_svec(sv));
        roots = jl_svec_data(sv);
    }
    else if (se->gcframe.nroots) {
        roots = se->roots;
    }
    jl_varbinding_t *v = e->vars;
    int i = 0, j = 1;
    while (v != NULL) {
        assert(roots != NULL);
        if (v->existential) {
            if (v->lb != roots[i] || v->ub != roots[i + 1])
                return 0; // check if bounds changed
            if (is_leaf_typevar(v->var) && v->occurs_inv == 0 && v->occurs_cov > 1 && se->buf[j] <= 1)
                return 0; // check if a variable became digonal from non-diagonal
        }
        i += 3; // lb, ub, innervars
        j += 3;
        v = v->prev;
    }
    return 1;
}

// subtype for variable bounds consistency check. needs its own forall/exists environment.
static int subtype_ccheck(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_varbinding_t *vb)
{
    if (jl_is_long(x) && jl_is_long(y))
        return jl_unbox_long(x) == jl_unbox_long(y) + e->Loffset;
    if (x == y)
        return 1;
    if (x == jl_bottom_type && jl_is_type(y))
        return 1;
    if (y == (jl_value_t*)jl_any_type && jl_is_type(x))
        return 1;
    if (jl_is_uniontype(x) && jl_egal(x, y))
        return 1;
    if (x == (jl_value_t*)jl_any_type && jl_is_datatype(y))
        return 0;
    if (obviously_in_union(y, x))
        return 1;
    jl_saved_unionstate_t oldLunions; push_unionstate(&oldLunions, &e->Lunions);
    // a variable's bound is a subtype question: memberships count (compiler §4.5), but for a variable bound
    // inside an invariant parameter's equality, which is part of that equality's declared structure
    int noentry = e->noentry;
    if (!(noentry && vb != NULL && vb->depth0 >= e->noentry_depth))
        e->noentry = 0;
    int sub = local_forall_exists_subtype(x, y, e, 0, 1);
    e->noentry = noentry;
    pop_unionstate(&e->Lunions, &oldLunions);
    return sub;
}

static int subtype_left_var(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    if (jl_is_long(x) && jl_is_long(y))
        return jl_unbox_long(x) == jl_unbox_long(y) + e->Loffset;
    if (x == y && !(jl_is_unionall(y)))
        return 1;
    if (x == jl_bottom_type && jl_is_type(y))
        return 1;
    if (y == (jl_value_t*)jl_any_type && jl_is_type(x))
        return 1;
    if (jl_is_uniontype(x) && jl_egal(x, y))
        return 1;
    if (x == (jl_value_t*)jl_any_type && jl_is_datatype(y))
        return 0;
    return subtype(x, y, e, param);
}

// use the current context to record where a variable occurred, for the purpose
// of determining whether the variable is concrete.
static void record_var_occurrence(jl_varbinding_t *vb, jl_stenv_t *e, int param) JL_NOTSAFEPOINT
{
    if (vb != NULL && param) {
        // saturate counters at 2; we don't need values bigger than that
        if (param == 2 && e->invdepth > vb->depth0) {
            if (vb->occurs_inv < 2)
                vb->occurs_inv++;
        }
        else if (vb->occurs_cov < 2) {
            vb->occurs_cov++;
        }
        // Always set `max_offset` to `-1` during the 1st round intersection.
        // Would be recovered in `intersect_varargs`/`subtype_tuple_varargs` if needed.
        if (!vb->intersected)
            vb->max_offset = -1;
    }
}

// is var x's quantifier outside y's in nesting order
static int var_outside(jl_stenv_t *e, jl_tvar_t *x, jl_tvar_t *y)
{
    jl_varbinding_t *btemp = e->vars;
    while (btemp != NULL) {
        if (btemp->var == x) return 0;
        if (btemp->var == y) return 1;
        btemp = btemp->prev;
    }
    return 0;
}

static jl_value_t *intersect_aside(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int depth);

static int reachable_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e);

// A type is under its own wrapper, whatever met the wrapper's bounds -----------------------------
// `W{Int,M}`, of `struct W{P, X<:Marked}`, exists because M met the bound when the type was made. So the bound is met for it
// in every world, by the declared types too, also after M has left the set: what is under the wrapper's own bound is given,
// and no membership is asked. A bound that is tighter than the wrapper's own is asked as any other.

// The bound that the wrapper of `t` puts on its parameter `i` (the upper or the lower), at the parameters of `t`; NULL where
// it asks no open set and names no parameter, and where making `t` did not ask it: a free variable in the parameter or in
// the bound.
static jl_value_t *made_bound(jl_datatype_t *t, size_t i, int upper)
{
    jl_value_t *w = t->name->wrapper, *p = jl_tparam(t, i);
    for (size_t j = 0; j < i; j++)
        w = ((jl_unionall_t*)w)->body;
    jl_value_t *b = upper ? ((jl_unionall_t*)w)->var->ub : ((jl_unionall_t*)w)->var->lb;
    if (b == (upper ? (jl_value_t*)jl_any_type : jl_bottom_type) || !jl_is_type(p) || jl_has_free_typevars(p))
        return NULL;
    int names = 0;
    JL_GC_PUSH1(&b);
    w = t->name->wrapper;
    for (size_t j = 0; j < i && b != NULL; j++) { // a bound that names the parameters before it
        jl_tvar_t *v = ((jl_unionall_t*)w)->var;
        if (jl_has_typevar(b, v)) {
            names = 1;
            b = jl_substitute_var_nothrow(b, v, jl_tparam(t, j), 1);
        }
        w = ((jl_unionall_t*)w)->body;
    }
    JL_GC_POP();
    return b != NULL && !jl_has_free_typevars(b) && (names || jl_has_open_set_in(b) || jl_has_open_set_in(p)) ? b : NULL;
}

// Questions by the declared types: no membership entry is in force in world 1, since each is declared in a later one. The
// could-join mode is off for them: it asks what could join, they what holds without a membership.
typedef struct { size_t world; int could; } jl_declared_t;
static jl_declared_t declared_begin(void) JL_NOTSAFEPOINT
{
    int could = jl_set_membership_could(0);
    jl_declared_t last = {jl_set_membership_query_world(1), could};
    return last;
}
static void declared_end(jl_declared_t last) JL_NOTSAFEPOINT
{
    jl_set_membership_query_world(last.world);
    if (last.could)
        jl_set_membership_could(1);
}

static int subtype_ccheck_declared(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_varbinding_t *vb)
{
    if (x == y)
        return 1;
    jl_declared_t last = declared_begin();
    int sub = subtype_ccheck(x, y, e, vb);
    declared_end(last);
    return sub;
}

// Whether a question at the bound `b` leaves every variable as it is: each one that `b` names has its one value. An open one
// would take the wrapper's bound, though it need only hold the parameter: `W{Int,Int}` is a `W{S,T} where {T, S<:T}` at T = Int,
// and not at T = Marked.
static int binds_none(jl_value_t *b, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (!jl_has_free_typevars(b))
        return 1;
    for (jl_varbinding_t *v = e->vars; v != NULL; v = v->prev) {
        if ((!obviously_egal(v->lb, v->ub) || jl_has_free_typevars(v->lb)) && jl_has_typevar(b, v->var))
            return 0;
    }
    return 1;
}

// The variable of `vb` is compared with `x`, the parameter `i` of `t`: whether its bounds hold, each given by `t` or asked,
// one of them given. Then the variable is `x`.
static int meets_by_making(jl_varbinding_t *vb, jl_value_t *x, jl_datatype_t *t, size_t i, jl_stenv_t *e)
{
    if (vb->ub == (jl_value_t*)jl_any_type && vb->lb == jl_bottom_type)
        return 0; // (no bound is asked)
    jl_value_t *ub = NULL, *lb = NULL;
    JL_GC_PUSH2(&ub, &lb);
    ub = made_bound(t, i, 1);
    lb = made_bound(t, i, 0);
    int ans = 0;
    if (ub == vb->ub && vb->lb == jl_bottom_type) { // (the wrapper's own variable)
        ans = 1;
    }
    else if (ub != NULL || lb != NULL) {
        jl_savedenv_t se; // (a question at a bound that names other variables binds them)
        save_env(e, &se, 1);
        jl_datatype_t *last = e->giving;
        e->giving = t;
        int gu = ub != NULL && binds_none(vb->ub, e) && subtype_ccheck_declared(ub, vb->ub, e, vb);
        int gl = lb != NULL && vb->lb != jl_bottom_type && binds_none(vb->lb, e) && subtype_ccheck_declared(vb->lb, lb, e, vb);
        e->giving = last;
        ans = (gu || gl) && (gu || subtype_ccheck(x, vb->ub, e, vb)) && (gl || subtype_ccheck(vb->lb, x, e, vb));
        if (!ans)
            restore_env(e, &se, 1);
        free_env(&se);
    }
    if (ans) {
        vb->lb = vb->ub = x;
        vb->given = e->intersection ? NULL : t;
    }
    JL_GC_POP();
    return ans;
}

// A value of the variable, or a parameter of a type that asks less, says nothing of the variable's own bounds
// (`Tuple{W{Int,X}, X} where X<:Marked`): they are asked there, whichever place the walk meets first.
static int given_holds(jl_varbinding_t *vb, jl_stenv_t *e)
{
    return vb->given == NULL || vb->given == e->giving || (subtype_ccheck(vb->ub, vb->var->ub, e, vb) && subtype_ccheck(vb->var->lb, vb->lb, e, vb));
}

// check that type var `b` is <: `a`, and update b's upper bound.
static int var_lt(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int param)
{
    jl_varbinding_t *bb = lookup(e, b);
    if (bb == NULL)
        return e->ignore_free || subtype_left_var(b->ub, a, e, param);
    record_var_occurrence(bb, e, param);
    assert(!jl_is_long(a) || e->Loffset == 0);
    if (e->Loffset != 0 && !jl_is_typevar(a) &&
        a != jl_bottom_type && a != (jl_value_t *)jl_any_type)
        return 0;
    if (!bb->existential)  // check ∀b . b<:a
        return subtype_left_var(bb->ub, a, e, param);
    if (bb->ub == a)
        return 1;
    if (!((bb->lb == jl_bottom_type && !jl_is_type(a) && !jl_is_typevar(a)) || subtype_ccheck(bb->lb, a, e, bb)))
        return 0;
    // for this to work we need to compute issub(left,right) before issub(right,left),
    // since otherwise the issub(a, bb.ub) check in var_gt becomes vacuous.
    if (e->intersection) {
        jl_value_t *ub = intersect_aside(a, bb->ub, e, bb->depth0);
        JL_GC_PUSH1(&ub);
        if (ub != (jl_value_t*)b && (!jl_is_typevar(ub) || !reachable_var(ub, b, e)))
            bb->ub = ub;
        JL_GC_POP();
    }
    else {
        bb->ub = simple_meet(bb->ub, a, 1);
    }
    assert(bb->ub != (jl_value_t*)b);
    if (jl_is_typevar(a)) {
        jl_varbinding_t *aa = lookup(e, (jl_tvar_t*)a);
        if (aa && !aa->existential && in_union(bb->lb, a) && bb->depth0 != aa->depth0 && var_outside(e, b, (jl_tvar_t*)a)) {
            // an "exists" var cannot equal a "forall" var inside it unless the forall
            // var has equal bounds.
            return subtype_left_var(aa->ub, aa->lb, e, param);
        }
    }
    return 1;
}

// check that type var `b` is >: `a`, and update b's lower bound.
static int var_gt(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int param)
{
    jl_varbinding_t *bb = lookup(e, b);
    if (bb == NULL)
        return e->ignore_free || subtype_left_var(a, b->lb, e, param);
    record_var_occurrence(bb, e, param);
    assert(!jl_is_long(a) || e->Loffset == 0);
    if (e->Loffset != 0 && !jl_is_typevar(a) &&
        a != jl_bottom_type && a != (jl_value_t *)jl_any_type)
        return 0;
    if (!bb->existential)  // check ∀b . b>:a
        return subtype_left_var(a, bb->lb, e, param);
    if (!given_holds(bb, e))
        return 0;
    if (bb->lb == a)
        return 1;
    if (!((bb->ub == (jl_value_t*)jl_any_type && !jl_is_type(a) && !jl_is_typevar(a)) || subtype_ccheck(a, bb->ub, e, bb)))
        return 0;
    // A variable that an invariant position fixed has that one value: what is under it through a membership adds nothing
    // to it (`Vector{T}` at `Vector{X}` beside a `T` at a member of X: T is X, not `Union{X, S}`; compiler §4.9). A plain
    // type's join drops what is under it by the declared types; a union with a set keeps its members.
    jl_value_t *lb;
    if (jl_has_open_set_in(bb->ub) && obviously_egal(bb->lb, bb->ub))
        lb = bb->lb;
    else if (jl_has_open_set_in(bb->ub) && obviously_egal(a, bb->ub))
        lb = a;
    else
        lb = simple_join(bb->lb, a);
    JL_GC_PUSH1(&lb);
    if (!e->intersection || !jl_is_typevar(lb) || !reachable_var(lb, b, e))
        bb->lb = lb;
    JL_GC_POP();
    // this bound should not be directly circular
    assert(bb->lb != (jl_value_t*)b);
    if (jl_is_typevar(a)) {
        jl_varbinding_t *aa = lookup(e, (jl_tvar_t*)a);
        if (aa && !aa->existential && bb->depth0 != aa->depth0 && param == 2 && var_outside(e, b, (jl_tvar_t*)a))
            return subtype_left_var(aa->ub, aa->lb, e, param);
    }
    return 1;
}

static int subtype_var(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int R, int param)
{
    if (e->intersection) {
        jl_varbinding_t *bb = lookup(e, (jl_tvar_t*)b);
        jl_value_t *bub = bb ? bb->ub : ((jl_tvar_t*)b)->ub;
        jl_value_t *blb = bb ? bb->lb : ((jl_tvar_t*)b)->lb;
        if (bub == blb && jl_is_typevar(bub)) {
            int sub = subtype_var((jl_tvar_t *)bub, a, e, R, param);
            return sub;
        }
    }
    if (e->Loffset != 0 && jl_is_long(a)) {
        int old_offset = R ? -e->Loffset : e->Loffset;
        jl_value_t *na = jl_box_long(jl_unbox_long(a) + old_offset);
        JL_GC_PUSH1(&na);
        e->Loffset = 0;
        int sub = R ? var_gt(b, na, e, param) : var_lt(b, na, e, param);
        e->Loffset = R ? -old_offset : old_offset;
        JL_GC_POP();
        return sub;
    }
    return R ? var_gt(b, a, e, param) : var_lt(b, a, e, param);
}

// check that a type is concrete or quasi-concrete (Type{T}).
// this is used to check concrete typevars:
// issubtype is false if the lower bound of a concrete type var is not concrete.
int is_leaf_bound(jl_value_t *v) JL_NOTSAFEPOINT
{
    if (v == jl_bottom_type)
        return 1;
    if (jl_is_datatype(v)) {
        if (((jl_datatype_t*)v)->name->abstract) {
            if (jl_is_type_type(v))
                return 1;//!jl_has_free_typevars(jl_tparam0(v));
            return 0;
        }
        return ((jl_datatype_t*)v)->isconcretetype;
    }
    return !jl_is_type(v) && !jl_is_typevar(v);
}

static int is_leaf_typevar(jl_tvar_t *v) JL_NOTSAFEPOINT
{
    return is_leaf_bound(v->lb);
}

static jl_value_t *widen_Type(jl_value_t *t JL_PROPAGATES_ROOT) JL_NOTSAFEPOINT
{
    if (jl_is_type_type(t) && !jl_is_typevar(jl_tparam0(t)))
        return jl_typeof(jl_tparam0(t));
    if (jl_is_uniontype(t)) {
        jl_value_t *a = widen_Type(((jl_uniontype_t*)t)->a);
        jl_value_t *b = widen_Type(((jl_uniontype_t*)t)->b);
        if (a == b)
            return a;
    }
    return t;
}

// convert a type with free variables to a typevar bounded by a UnionAll-wrapped
// version of that type.
// TODO: This loses some inference precision. For example in a case where a
// variable bound is `Vector{_}`, we could potentially infer `Type{Vector{_}} where _`,
// but this causes us to infer the larger `Type{T} where T<:Vector` instead.
// However this is needed because many contexts check `isa(sp, TypeVar)` to determine
// when a static parameter value is not known exactly.
static jl_value_t *fix_inferred_var_bound(jl_tvar_t *var, jl_value_t *ty JL_MAYBE_UNROOTED)
{
    if (ty == NULL) // may happen if the user is intersecting with an incomplete type
        return (jl_value_t*)var;
    if (!jl_is_typevar(ty) && jl_has_free_typevars(ty)) {
        jl_value_t *ans = ty;
        jl_array_t *vs = NULL;
        JL_GC_PUSH2(&ans, &vs);
        vs = jl_find_free_typevars(ty);
        int i;
        for (i = 0; i < jl_array_nrows(vs); i++) {
            ans = jl_type_unionall((jl_tvar_t*)jl_array_ptr_ref(vs, i), ans);
        }
        ans = (jl_value_t*)jl_new_typevar(var->name, jl_bottom_type, ans);
        JL_GC_POP();
        return ans;
    }
    return ty;
}

static int var_occurs_inside(jl_value_t *v, jl_tvar_t *var, int inside, int want_inv) JL_NOTSAFEPOINT;

typedef int (*tvar_callback)(void*, int8_t, jl_stenv_t *, int);

static int var_occurs_invariant(jl_value_t *v, jl_tvar_t *var) JL_NOTSAFEPOINT
{
    return var_occurs_inside(v, var, 0, 1);
}

static jl_unionall_t *unalias_unionall(jl_unionall_t *u, jl_stenv_t *e)
{
    jl_varbinding_t *btemp = e->vars;
    // if the var for this unionall (based on identity) already appears somewhere
    // in the environment, rename to get a fresh var.
    JL_GC_PUSH1(&u);
    while (btemp != NULL) {
        int aliased = btemp->var == u->var ||
            // outer var can only refer to inner var if bounds changed (mainly for subtyping path)
            (btemp->lb != btemp->var->lb && jl_has_typevar(btemp->lb, u->var)) ||
            (btemp->ub != btemp->var->ub && jl_has_typevar(btemp->ub, u->var));
        if (!aliased && btemp->innervars != NULL) {
            for (size_t i = 0; i < jl_array_len(btemp->innervars); i++) {
                jl_tvar_t *ivar = (jl_tvar_t*)jl_array_ptr_ref(btemp->innervars, i);
                if (ivar == u->var) {
                    aliased = 1;
                    break;
                }
            }
        }
        if (aliased) {
            u = jl_rename_unionall(u);
            break;
        }
        btemp = btemp->prev;
    }
    JL_GC_POP();
    return u;
}

static int subtype_unionall(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e, int8_t R, int param)
{
    u = unalias_unionall(u, e);
    jl_varbinding_t vb = { u->var, u->var->lb, u->var->ub, R, 0, 0, 0, 0, 0, 0, 0, 0,
                           e->invdepth, NULL, e->vars };
    JL_GC_PUSH4(&u, &vb.lb, &vb.ub, &vb.innervars);
    e->vars = &vb;
    int ans;
    if (R) {
        e->envidx++;
        ans = subtype(t, u->body, e, param);
        e->envidx--;
        // widen Type{x} to typeof(x) in argument position
        if (!vb.occurs_inv)
            vb.lb = widen_Type(vb.lb);
        }
    else
        ans = subtype(u->body, t, e, param);

    // handle the "diagonal dispatch" rule, which says that a type var occurring more
    // than once, and only in covariant position, is constrained to concrete types. E.g.
    //  ( Tuple{Int, Int}    <: Tuple{T, T} where T) but
    // !( Tuple{Int, String} <: Tuple{T, T} where T)
    // Then check concreteness by checking that the lower bound is not an abstract type.
    int diagonal = vb.occurs_cov > 1 && !var_occurs_invariant(u->body, u->var);
    if (ans && (vb.concrete || (diagonal && is_leaf_typevar(u->var)))) {
        if (vb.concrete && !diagonal && !is_leaf_bound(vb.ub)) {
            // a non-diagonal var can only be a subtype of a diagonal var if its
            // upper bound is concrete.
            ans = 0;
        }
        else if (jl_is_typevar(vb.lb)) {
            jl_tvar_t *v = (jl_tvar_t*)vb.lb;
            jl_varbinding_t *vlb = lookup(e, v);
            if (vlb)
                vlb->concrete = 1;
        }
        else if (!is_leaf_bound(vb.lb)) {
            ans = 0;
        }
    }

    e->vars = vb.prev;

    if (!ans) {
        JL_GC_POP();
        return 0;
    }

    jl_varbinding_t *btemp = e->vars;
    if (vb.lb != vb.ub) {
        while (btemp != NULL) {
            jl_value_t *vu = btemp->ub;
            jl_value_t *vl = btemp->lb;
            // TODO: this takes a significant amount of time
            if (btemp->depth0 != vb.depth0 &&
                ((vu != (jl_value_t*)vb.var && btemp->var->ub != vu && var_occurs_inside(vu, vb.var, 0, 0)) ||
                 (vl != (jl_value_t*)vb.var && btemp->var->lb != vl && var_occurs_inside(vl, vb.var, 0, 0)))) {
                ans = 0; break;
            }
            btemp = btemp->prev;
        }
    }

    // fill variable values into `envout` up to `envsz`
    if (R && ans && e->envidx < e->envsz) {
        jl_value_t *val;
        if (vb.intvalued && vb.lb == (jl_value_t*)jl_any_type)
            val = (jl_value_t*)jl_wrap_vararg(NULL, NULL, 0, 0); // special token result that represents N::Int in the envout
        else if (!vb.occurs_inv && vb.lb != jl_bottom_type)
            val = is_leaf_bound(vb.lb) ? vb.lb : (jl_value_t*)jl_new_typevar(u->var->name, jl_bottom_type, vb.lb);
        else if (vb.lb == vb.ub)
            val = vb.lb;
        else if (vb.lb != jl_bottom_type)
            // TODO: for now return the least solution, which is what
            // method parameters expect.
            val = vb.lb;
        else if (vb.lb == u->var->lb && vb.ub == u->var->ub)
            val = (jl_value_t*)u->var;
        else
            val = (jl_value_t*)jl_new_typevar(u->var->name, vb.lb, vb.ub);
        jl_value_t *oldval = e->envout[e->envidx];
        // if we try to assign different variable values (due to checking
        // multiple union members), consider the value unknown.
        if (oldval && !jl_egal(oldval, val))
            e->envout[e->envidx] = (jl_value_t*)u->var;
        else
            e->envout[e->envidx] = val;
        // TODO: substitute the value (if any) of this variable into previous envout entries
    }

    JL_GC_POP();
    return ans;
}

// check n <: (length of vararg type v)
static int check_vararg_length(jl_value_t *v, ssize_t n, jl_stenv_t *e)
{
    jl_value_t *N = jl_unwrap_vararg_num(v);
    // only do the check if N is free in the tuple type's last parameter
    if (N) {
        jl_value_t *nn = jl_box_long(n);
        JL_GC_PUSH1(&nn);
        e->invdepth++;
        int ans = subtype(nn, N, e, 2) && subtype(N, nn, e, 0);
        e->invdepth--;
        JL_GC_POP();
        if (!ans)
            return 0;
    }
    return 1;
}

static int forall_exists_equal(jl_value_t *x, jl_value_t *y, jl_stenv_t *e);

// Memberships (compiler §4.5). An entry on a TypeName relates the types its
// member pattern matches to its set's instance as a declared supertype relates a
// type to its supertype. Where a type's supertype chain misses an open set,
// subtyping continues from the instance of each live entry of the type and of
// each type on its chain, in the same environment. So memberships compose with
// each other and with declared supertypes, and a set's parameters compare as any
// type's parameters do: invariant, with `X{<:T}` and `X{>:T}` given by the
// variables of the right-hand side.

// The world membership questions answer in (compiler §4.11): the task's query world, set for the
// length of a query by the contexts whose task world is frozen below the entries (inference,
// method matching, a declaration) and restored by exception handlers as the world age is; else
// the task's world age. With no task (0), a query sees every entry.

// set the task's query world, returning the previous value for the caller to restore
// the current task, or NULL on a thread without one; inline, since method matching and
// subtyping ask it on every query
STATIC_INLINE jl_task_t *query_task(void) JL_NOTSAFEPOINT
{
    jl_gcframe_t **pgcstack = jl_get_pgcstack();
    return pgcstack == NULL ? NULL : container_of(pgcstack, jl_task_t, gcstack);
}

// The task's query world keeps one more bit, its highest: the could-join mode (compiler §4.7, §5.2). A query in
// that mode answers in the world where every type that could become a member of a set has joined it: a type that is
// no `never_member` meets every set, and no intersection is unmet. Dispatch's own state is computed in it (the
// methods an insertion meets, the guards of a cache entry at a widened signature), so that no later membership
// changes that state. Setting the query world keeps the bit; the exception handlers restore both as one field.
#define MEMBERSHIP_COULD_BIT ((size_t)1 << (8 * sizeof(size_t) - 1))
// The next bit: a type is made that nobody applies: a type's field (`inst_ftypes`, compiler §4.8), or in a meet
// (`meet_substitute`). It is here so that a handler
// restores it, also after a stack overflow at any place, and a task starts without it.
#define MEMBERSHIP_FIELDS_BIT (MEMBERSHIP_COULD_BIT >> 1)
// The third: the order of two signatures is being asked (compiler §5.2). It reads the declared supertypes and the
// supertraits, a set's own entries; a type's membership in a set changes no order, so none outlives a membership.
#define MEMBERSHIP_ORDER_BIT (MEMBERSHIP_COULD_BIT >> 2)
#define MEMBERSHIP_BITS (MEMBERSHIP_COULD_BIT | MEMBERSHIP_FIELDS_BIT | MEMBERSHIP_ORDER_BIT)

JL_DLLEXPORT size_t jl_set_membership_query_world(size_t world) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    if (ct == NULL)
        return 0;
    size_t last = ct->membership_world;
    ct->membership_world = (world & ~MEMBERSHIP_BITS) | (last & MEMBERSHIP_BITS);
    return last & ~MEMBERSHIP_BITS;
}

// the task's query world (0: unset)
JL_DLLEXPORT size_t jl_membership_query_world(void) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    return ct ? (ct->membership_world & ~MEMBERSHIP_BITS) : 0;
}

static int set_membership_bit(size_t bit, int on) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    if (ct == NULL)
        return 0;
    int last = (ct->membership_world & bit) != 0;
    if (on)
        ct->membership_world |= bit;
    else
        ct->membership_world &= ~bit;
    return last;
}

// the could-join mode on (1) or off (0) for the current task, returning the previous setting
JL_DLLEXPORT int jl_set_membership_could(int on) JL_NOTSAFEPOINT
{
    return set_membership_bit(MEMBERSHIP_COULD_BIT, on);
}

int jl_set_making_fields(int on) JL_NOTSAFEPOINT
{
    return set_membership_bit(MEMBERSHIP_FIELDS_BIT, on);
}

// the order's mode on (1) or off (0), returning the previous setting
int jl_set_membership_order(int on) JL_NOTSAFEPOINT
{
    return set_membership_bit(MEMBERSHIP_ORDER_BIT, on);
}

int jl_making_fields(void) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    return ct != NULL && (ct->membership_world & MEMBERSHIP_FIELDS_BIT) != 0;
}

int jl_membership_could_mode(void) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    return ct != NULL && (ct->membership_world & MEMBERSHIP_COULD_BIT) != 0;
}

int jl_membership_order_mode(void) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    return ct != NULL && (ct->membership_world & MEMBERSHIP_ORDER_BIT) != 0;
}

// How often code run by an evaluation at compile time asked for a membership on this thread, but not inference it
// started: such an evaluation has no edge to what it asked (compiler §4.8). It does not yield.
static __thread size_t membership_asked = 0;
JL_DLLEXPORT size_t jl_membership_asked(void) JL_NOTSAFEPOINT { return membership_asked; }

static size_t jl_membership_world(void) JL_NOTSAFEPOINT
{
    jl_task_t *ct = query_task();
    size_t world = ct ? ct->membership_world & ~MEMBERSHIP_BITS : 0;
    // (a question by the declared types, asked in world 1, asks for no membership: its answer is the same in every world)
    if (ct && ct->ptls->in_pure_callback && world != 1)
        membership_asked++;
    if (world)
        return world;
    return ct ? ct->world_age : 0;
}

static int entry_live(jl_membership_t *en, size_t world) JL_NOTSAFEPOINT
{
    return world == 0 || (en->min_world <= world && world <= jl_atomic_load_relaxed(&en->max_world));
}

// an entry for a type value: its pattern is Type{S}, kept on S's TypeName (compiler
// §4.10). It answers `Type{S} <: X` (S isa X), never `S <: X`.
static int entry_for_value(jl_membership_t *en) JL_NOTSAFEPOINT
{
    jl_value_t *p = jl_unwrap_unionall(en->member);
    return jl_is_datatype(p) && ((jl_datatype_t*)p)->name == jl_type_typename;
}

// the TypeName holding the entries of the type value x = Type{S}, else NULL
static jl_typename_t *value_entries_home(jl_datatype_t *x) JL_NOTSAFEPOINT
{
    if (x->name != jl_type_typename || jl_nparams(x) != 1)
        return NULL;
    jl_value_t *s = jl_unwrap_unionall(jl_tparam0(x));
    return jl_is_datatype(s) ? ((jl_datatype_t*)s)->name : NULL;
}

// whether entry `en` is one of x's further supertypes toward the set `yname`: live,
// of the right kind (a type value's or a type's), and its set reaches `yname`
// (compiler §4.5: only entries whose set reaches the queried set are choices)
// the pruning by reachability, on unless a measurement switches it off (E-270)
static int membership_prune = 1;
JL_DLLEXPORT int jl_set_membership_prune(int on) JL_NOTSAFEPOINT
{
    int last = membership_prune;
    membership_prune = on;
    return last;
}

static int entry_counts(jl_membership_t *en, int value, jl_typename_t *yname, size_t world) JL_NOTSAFEPOINT
{
    if (!entry_live(en, world) || entry_for_value(en) != value)
        return 0;
    return !membership_prune || yname == NULL || en->set == yname ||
           jl_typename_reaches(en->set, yname, world);
}

// whether an entry of x's can lead to the set `yname` in the current query world:
// an entry of x's TypeName or of a type on its supertype chain, or, for the type
// value Type{S}, an entry of S's for the value (compiler §4.5, §4.10). When none
// can, `x <: y` is false without the walk.
static int typename_reaches_r(jl_typename_t *from, jl_typename_t *to, size_t world,
                              size_t *lo, size_t *hi) JL_NOTSAFEPOINT;
static void narrow_by_entry(jl_membership_t *en, size_t world, size_t *lo, size_t *hi) JL_NOTSAFEPOINT;
static int reach_memo_get(void *from, void *to, int mode, size_t world, int *ans,
                          size_t *lo, size_t *hi) JL_NOTSAFEPOINT;
static void reach_memo_put(void *from, void *to, int mode, size_t lo, size_t hi, int ans) JL_NOTSAFEPOINT;

// one list of entries of x's toward yname, with the world range of the answer
static int list_may_reach(jl_svec_t *list, int value, jl_typename_t *yname, size_t world,
                          size_t *lo, size_t *hi) JL_NOTSAFEPOINT
{
    for (size_t i = 0; i < jl_svec_len(list); i++) {
        jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
        if (entry_for_value(en) != value)
            continue;
        narrow_by_entry(en, world, lo, hi);
        if (entry_live(en, world) &&
            (en->set == yname || typename_reaches_r(en->set, yname, world, lo, hi)))
            return 1;
    }
    return 0;
}

static int membership_may_reach(jl_datatype_t *x, jl_typename_t *yname)
{
    size_t world = jl_membership_world();
    if (!membership_prune || world == 0 || jl_membership_could_mode())
        return 1; // in the could-join mode an entry toward any set may still be declared
    jl_typename_t *vhome = value_entries_home(x);
    int mode = vhome != NULL ? 2 : 1;
    jl_typename_t *from = vhome != NULL ? vhome : x->name;
    int ans = 0;
    size_t lo = 1, hi = jl_atomic_load_acquire(&jl_world_counter);
    if (reach_memo_get(from, yname, mode, world, &ans, &lo, &hi))
        return ans;
    if (vhome != NULL) {
        ans = list_may_reach(jl_typename_memberships(vhome), 1, yname, world, &lo, &hi);
    }
    else {
        for (jl_datatype_t *xd = x; !ans && xd != NULL && xd != jl_any_type; xd = xd->super)
            ans = list_may_reach(jl_typename_memberships(xd->name), 0, yname, world, &lo, &hi);
    }
    reach_memo_put(from, yname, mode, lo, hi, ans);
    return ans;
}

// the instance side of an entry: its own variables (an instance for every value
// of a parameter, traits §3.4's input parameters) join the walk as existential
// variables, as a UnionAll's on the right of `<:` do
static int subtype_entry_instance(jl_value_t *inst, jl_value_t *y, jl_stenv_t *e, int param)
{
    if (!jl_is_unionall(inst))
        return subtype(inst, y, e, param);
    jl_unionall_t *u = unalias_unionall((jl_unionall_t*)inst, e);
    jl_varbinding_t vb = { u->var, u->var->lb, u->var->ub, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                           e->invdepth, NULL, e->vars };
    JL_GC_PUSH4(&u, &vb.lb, &vb.ub, &vb.innervars);
    e->vars = &vb;
    int ans = subtype_entry_instance(u->body, y, e, param);
    e->vars = vb.prev;
    JL_GC_POP();
    return ans;
}

// x <: y through one entry: there are values of the entry's variables with
// x <: pattern and instance <: y. The pattern's variables join the walk as
// existential variables; the match with x pins them, and a pinned variable is
// substituted into the instance, so the right-hand side's variables bind to its
// value. npat counts the pattern variables pushed so far.
static int subtype_entry_body(jl_value_t *x, jl_value_t *pat, jl_value_t *inst, jl_value_t *y,
                              jl_stenv_t *e, int param, int npat)
{
    if (!subtype(x, pat, e, param))
        return 0;
    jl_value_t **vals; // the values of the pinned variables, and the instance
    JL_GC_PUSHARGS(vals, npat + 1);
    vals[npat] = inst;
    size_t n = 0;
    jl_varbinding_t *b = e->vars;
    for (int k = 0; k < npat && inst != NULL; k++, b = b->prev) {
        // a value outside the set's parameter bounds is no instance: no match
        if (b->lb == b->ub || (jl_is_type(b->lb) && jl_is_type(b->ub) && obviously_egal(b->lb, b->ub))) {
            vals[n++] = b->lb;
            vals[npat] = inst = jl_substitute_var_nothrow(inst, b->var, b->lb, 1);
        }
    }
    int ans = inst != NULL && jl_instance_holds(inst, vals, n) && subtype_entry_instance(inst, y, e, param);
    JL_GC_POP();
    return ans;
}

static int subtype_entry(jl_value_t *x, jl_value_t *pat, jl_value_t *inst, jl_value_t *y,
                         jl_stenv_t *e, int param, int npat)
{
    if (!jl_is_unionall(pat))
        return subtype_entry_body(x, pat, inst, y, e, param, npat);
    jl_unionall_t *u = (jl_unionall_t*)pat;
    jl_value_t *body = u->body;
    // the instance's UnionAll chain starts with the pattern's variables
    // (jl_declare_membership checks it)
    if (jl_is_unionall(inst) && ((jl_unionall_t*)inst)->var == u->var)
        inst = ((jl_unionall_t*)inst)->body;
    jl_varbinding_t vb = { u->var, u->var->lb, u->var->ub, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                           e->invdepth, NULL, e->vars };
    JL_GC_PUSH6(&inst, &body, &vb.var, &vb.lb, &vb.ub, &vb.innervars);
    if (lookup(e, u->var) != NULL) {
        // the same entry is already on this path: rename its variable
        vb.var = jl_new_typevar(u->var->name, u->var->lb, u->var->ub);
        body = jl_substitute_var(body, u->var, (jl_value_t*)vb.var);
        inst = jl_substitute_var(inst, u->var, (jl_value_t*)vb.var);
    }
    e->vars = &vb;
    int ans = subtype_entry(x, body, inst, y, e, param, npat + 1);
    e->vars = vb.prev;
    JL_GC_POP();
    return ans;
}

// x <: y for an open set y, after x's supertype chain missed it: x has one more
// supertype per live entry of its TypeName and of each type on its chain. Which
// one leads to y is an existential choice, made as the choice among a union's
// members on the right of `<:` is, so the rest of the walk can revisit it.
static int subtype_membership(jl_datatype_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    // inside an invariant parameter's equality a membership is no answer (compiler §4.5)
    if (e->noentry)
        return 0;
    if (jl_membership_order_mode()) {
        // the order of two signatures reads the sets' own entries alone (compiler §5.2); in the could-join mode too, a
        // closed type (not `Any`) is under every set, also one declared under another set (`struct S <: X`)
        if (x != jl_any_type && !x->name->open_set && jl_membership_could_mode())
            return 1;
        while (x != jl_any_type && !x->name->open_set)
            x = x->super;
        if (x == jl_any_type)
            return 0;
    }
    // in the could-join mode x is under every set it could join (compiler §4.7)
    else if (jl_membership_could_mode()) {
        return jl_could_join((jl_value_t*)x, y);
    }
    size_t world = jl_membership_world();
    jl_value_t *yu = jl_unwrap_unionall(y);
    jl_typename_t *yname = jl_is_datatype(yu) ? ((jl_datatype_t*)yu)->name : NULL;
    // a type value's entries are on its type's TypeName; a type's, on its own and on
    // those of the types on its supertype chain
    jl_typename_t *vhome = value_entries_home(x);
    int value = vhome != NULL;
    jl_datatype_t *first = value ? NULL : x;
    int n = 0;
    if (value) {
        jl_svec_t *list = jl_typename_memberships(vhome);
        for (size_t i = 0; i < jl_svec_len(list); i++)
            n += entry_counts((jl_membership_t*)jl_svecref(list, i), 1, yname, world);
    }
    for (jl_datatype_t *xd = first; xd != NULL && xd != jl_any_type; xd = xd->super) {
        jl_svec_t *list = jl_typename_memberships(xd->name);
        for (size_t i = 0; i < jl_svec_len(list); i++)
            n += entry_counts((jl_membership_t*)jl_svecref(list, i), 0, yname, world);
    }
    if (n == 0)
        return 0;
    int k = 0;
    while (k < n - 1 && pick_union_decision(e, 1))
        k++;
    if (value) {
        jl_svec_t *list = jl_typename_memberships(vhome);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (!entry_counts(en, 1, yname, world) || k-- > 0)
                continue;
            // entries are never removed from a TypeName's list, so the TypeName
            // (rooted through x) keeps en alive
            JL_GC_PROMISE_ROOTED(en);
            return subtype_entry((jl_value_t*)x, en->member, en->instance, y, e, param, 0);
        }
    }
    for (jl_datatype_t *xd = first; xd != NULL && xd != jl_any_type; xd = xd->super) {
        jl_svec_t *list = jl_typename_memberships(xd->name);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (!entry_counts(en, 0, yname, world) || k-- > 0)
                continue;
            JL_GC_PROMISE_ROOTED(en);
            return subtype_entry((jl_value_t*)xd, en->member, en->instance, y, e, param, 0);
        }
    }
    return 0;
}

// Reachability between TypeNames (compiler §4.5), memoized per world range. An answer
// holds for the worlds in which every entry its walk examined keeps the visibility it
// had in the asked world; it is capped at the world counter when computed, since a
// later membership has a later min_world. Lock-free: a seqlock per slot; a racing
// writer skips. Keys are TypeName addresses, which TypeNames keep for the session.
#define REACH_MEMO_SIZE 4096
typedef struct {
    _Atomic(size_t) seq;
    _Atomic(void*) from;
    _Atomic(void*) to;
    _Atomic(size_t) lo;
    _Atomic(size_t) hi;
    _Atomic(int) mode_ans;
} reach_slot_t;
static reach_slot_t reach_memo[REACH_MEMO_SIZE];

static reach_slot_t *reach_slot(void *from, void *to, int mode) JL_NOTSAFEPOINT
{
    uint64_t h = ((uint64_t)(uintptr_t)from * 0x9E3779B97F4A7C15ull) ^
                 ((uint64_t)(uintptr_t)to * 0xC2B2AE3D27D4EB4Full) ^ (uint64_t)mode;
    return &reach_memo[(h >> 32) & (REACH_MEMO_SIZE - 1)];
}

static int reach_memo_get(void *from, void *to, int mode, size_t world, int *ans,
                          size_t *lo, size_t *hi) JL_NOTSAFEPOINT
{
    reach_slot_t *sl = reach_slot(from, to, mode);
    size_t q = jl_atomic_load_acquire(&sl->seq);
    if (q & 1)
        return 0;
    void *f = jl_atomic_load_relaxed(&sl->from);
    void *t = jl_atomic_load_relaxed(&sl->to);
    size_t l = jl_atomic_load_relaxed(&sl->lo);
    size_t h = jl_atomic_load_relaxed(&sl->hi);
    int ma = jl_atomic_load_relaxed(&sl->mode_ans);
    atomic_thread_fence(memory_order_acquire); // the field loads before the second seq load
    if (jl_atomic_load_acquire(&sl->seq) != q)
        return 0;
    if (f != from || t != to || (ma >> 1) != mode || world < l || world > h)
        return 0;
    *ans = ma & 1;
    if (*lo < l)
        *lo = l;
    if (*hi > h)
        *hi = h;
    return 1;
}

static void reach_memo_put(void *from, void *to, int mode, size_t lo, size_t hi, int ans) JL_NOTSAFEPOINT
{
    reach_slot_t *sl = reach_slot(from, to, mode);
    size_t q = jl_atomic_load_relaxed(&sl->seq);
    if ((q & 1) || !jl_atomic_cmpswap(&sl->seq, &q, q + 1))
        return;
    jl_atomic_store_relaxed(&sl->from, from);
    jl_atomic_store_relaxed(&sl->to, to);
    jl_atomic_store_relaxed(&sl->lo, lo);
    jl_atomic_store_relaxed(&sl->hi, hi);
    jl_atomic_store_relaxed(&sl->mode_ans, mode * 2 + ans);
    jl_atomic_store_release(&sl->seq, q + 2);
}

// narrow [*lo, *hi] around `world` to the worlds in which `en` has the visibility it has in `world`
static void narrow_by_entry(jl_membership_t *en, size_t world, size_t *lo, size_t *hi) JL_NOTSAFEPOINT
{
    size_t mn = en->min_world, mx = jl_atomic_load_relaxed(&en->max_world);
    if (mn > world) {
        if (*hi >= mn)
            *hi = mn - 1;
    }
    else if (mx < world) {
        if (*lo <= mx)
            *lo = mx + 1;
    }
    else {
        if (*lo < mn)
            *lo = mn;
        if (*hi > mx)
            *hi = mx;
    }
}

// does the TypeName `from` reach `to` along declared supertypes and the type entries
// live in `world` (0: every entry)? Narrows [*lo, *hi] to the worlds in which the
// answer holds. The order between two sets (compiler §5.2), the cycle check of jl_declare_membership,
// and the pruning of a walk's entries (compiler §4.4, §4.5) ask it.
static int typename_reaches_r(jl_typename_t *from, jl_typename_t *to, size_t world,
                              size_t *lo, size_t *hi) JL_NOTSAFEPOINT
{
    int ans = 0;
    if (world != 0 && reach_memo_get(from, to, 0, world, &ans, lo, hi))
        return ans;
    size_t mlo = 1, mhi = jl_atomic_load_acquire(&jl_world_counter);
    arraylist_t todo, seen;
    arraylist_new(&todo, 0);
    arraylist_new(&seen, 0);
    arraylist_push(&todo, from);
    while (!ans && todo.len > 0) {
        jl_typename_t *tn = (jl_typename_t*)arraylist_pop(&todo);
        if (tn == to) {
            ans = 1;
            break;
        }
        size_t i;
        for (i = 0; i < seen.len; i++)
            if (seen.items[i] == tn)
                break;
        if (i < seen.len)
            continue;
        arraylist_push(&seen, tn);
        if (tn->wrapper != NULL) {
            jl_datatype_t *super = ((jl_datatype_t*)jl_unwrap_unionall(tn->wrapper))->super;
            if (super != NULL && super != jl_any_type)
                arraylist_push(&todo, super->name);
        }
        jl_svec_t *list = jl_typename_memberships(tn);
        for (i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (entry_for_value(en))
                continue;
            if (world != 0)
                narrow_by_entry(en, world, &mlo, &mhi);
            if (entry_live(en, world))
                arraylist_push(&todo, en->set);
        }
    }
    arraylist_free(&todo);
    arraylist_free(&seen);
    if (world != 0) {
        reach_memo_put(from, to, 0, mlo, mhi, ans);
        if (*lo < mlo)
            *lo = mlo;
        if (*hi > mhi)
            *hi = mhi;
    }
    return ans;
}

int jl_typename_reaches(jl_typename_t *from, jl_typename_t *to, size_t world) JL_NOTSAFEPOINT
{
    size_t lo = 0, hi = ~(size_t)0;
    return typename_reaches_r(from, to, world, &lo, &hi);
}

// x <: y at an explicit world: the dispatch walk of a declaration asks at the
// declaration's world
int jl_membership_holds_at(jl_value_t *x, jl_value_t *y, size_t world)
{
    size_t last = jl_set_membership_query_world(world);
    int ans = jl_subtype(x, y);
    jl_set_membership_query_world(last);
    return ans;
}

// The next type above `d` whose TypeName may hold an entry for what is under it, or NULL. `Any` is under no set, and holds the
// entries of its type value (`Type{Any}`): a walk meets them where it starts at `Any`, a parameter.
static jl_datatype_t *next_with_entries(jl_datatype_t *d JL_PROPAGATES_ROOT) JL_NOTSAFEPOINT
{
    return d == jl_any_type || d->super == jl_any_type ? NULL : d->super;
}

// The world range over which the memberships that a question about t can read
// are what they are in `world`: each entry on a TypeName reachable from t, through
// parameters, supertypes and entries' instances, narrows [*lo, *hi] to the worlds
// in which its visibility equals its visibility in `world`. Dispatch bounds the
// validity of a match by it (compiler §5.3). Returns whether t reaches any entry.
static int membership_range_visit(jl_value_t *t, size_t world, size_t *lo, size_t *hi,
                                  arraylist_t *seen) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    if (jl_is_unionall(t)) {
        jl_unionall_t *u = (jl_unionall_t*)t;
        int a = membership_range_visit(u->var->lb, world, lo, hi, seen);
        int b = membership_range_visit(u->var->ub, world, lo, hi, seen);
        int c = membership_range_visit(u->body, world, lo, hi, seen);
        return a || b || c;
    }
    if (jl_is_uniontype(t)) {
        int a = membership_range_visit(((jl_uniontype_t*)t)->a, world, lo, hi, seen);
        int b = membership_range_visit(((jl_uniontype_t*)t)->b, world, lo, hi, seen);
        return a || b;
    }
    if (jl_is_vararg(t))
        return membership_range_visit(jl_unwrap_vararg(t), world, lo, hi, seen);
    if (!jl_is_datatype(t))
        return 0;
    jl_datatype_t *dt = (jl_datatype_t*)t;
    int found = 0;
    for (size_t i = 0; i < jl_nparams(dt); i++)
        found |= membership_range_visit(jl_tparam(dt, i), world, lo, hi, seen);
    for (jl_datatype_t *d = dt; d != NULL; d = next_with_entries(d)) {
        size_t i;
        for (i = 0; i < seen->len; i++)
            if (seen->items[i] == d->name)
                break;
        if (i < seen->len)
            continue;
        arraylist_push(seen, d->name);
        jl_svec_t *list = jl_typename_memberships(d->name);
        for (i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            found = 1;
            if (world != 0) {
                if (en->min_world > world) {
                    if (*hi >= en->min_world)
                        *hi = en->min_world - 1;
                }
                else if (jl_atomic_load_relaxed(&en->max_world) < world) {
                    if (*lo <= jl_atomic_load_relaxed(&en->max_world))
                        *lo = jl_atomic_load_relaxed(&en->max_world) + 1;
                }
                else {
                    if (*lo < en->min_world)
                        *lo = en->min_world;
                    if (*hi > jl_atomic_load_relaxed(&en->max_world))
                        *hi = jl_atomic_load_relaxed(&en->max_world);
                }
            }
            membership_range_visit(en->instance, world, lo, hi, seen);
        }
    }
    return found;
}

// whether a type, a type inside it, or a type on one of their supertype chains holds membership
// entries: without any, no membership can narrow the worlds of an answer about the type
JL_DLLEXPORT int jl_type_has_memberships(jl_value_t *t) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    if (jl_is_unionall(t)) {
        jl_unionall_t *u = (jl_unionall_t*)t;
        return jl_type_has_memberships(u->var->lb) || jl_type_has_memberships(u->var->ub) ||
               jl_type_has_memberships(u->body);
    }
    if (jl_is_uniontype(t))
        return jl_type_has_memberships(((jl_uniontype_t*)t)->a) ||
               jl_type_has_memberships(((jl_uniontype_t*)t)->b);
    if (jl_is_vararg(t))
        return jl_type_has_memberships(((jl_vararg_t*)t)->T);
    if (!jl_is_datatype(t))
        return 0;
    for (jl_datatype_t *d = (jl_datatype_t*)t; d != NULL; d = next_with_entries(d))
        if (jl_svec_len(jl_typename_memberships(d->name)) != 0)
            return 1;
    for (size_t i = 0; i < jl_nparams(t); i++)
        if (jl_type_has_memberships(jl_tparam(t, i)))
            return 1;
    return 0;
}


// The latest world in which an entry's visibility changed (compiler §5.3): a declaration, an image's
// activation, a redeclaration's end of the old entry and a refusal raise it, before their world is
// published.
// At a query in this world or later every entry is either in force from a world no later than
// it, with no end, or retired before it: the exact range is [w, ∞) with w no later than this world, so
// starting the range here is exact at its end and narrower at its start, and needs no walk.
static _Atomic(size_t) membership_last_change = 1;
void jl_membership_changed(size_t world) JL_NOTSAFEPOINT
{
    size_t old = jl_atomic_load_relaxed(&membership_last_change);
    while (old < world && !jl_atomic_cmpswap(&membership_last_change, &old, world))
        ;
}

// whether a range asked at `world` is taken without a walk (and without asking anything of the type)
int jl_membership_range_is_fast(size_t world) JL_NOTSAFEPOINT
{
    return world != 0 && world >= jl_atomic_load_acquire(&membership_last_change);
}

static void open_sets_in(jl_value_t *t, arraylist_t *out) JL_NOTSAFEPOINT;

// whether a kind of type object (`DataType`, `UnionAll`, `Union`, `Type{T}` with a free `T`) is at a covariant place
// of `t`: an argument, a union's component, a tuple's element (compiler §4.10)
JL_DLLEXPORT int jl_type_has_kind(jl_value_t *t) JL_NOTSAFEPOINT
{
    t = jl_unwrap_unionall(t);
    if (jl_is_uniontype(t))
        return jl_type_has_kind(((jl_uniontype_t*)t)->a) || jl_type_has_kind(((jl_uniontype_t*)t)->b);
    if (jl_is_vararg(t))
        return ((jl_vararg_t*)t)->T != NULL && jl_type_has_kind(((jl_vararg_t*)t)->T);
    if (!jl_is_datatype(t))
        return 0;
    jl_datatype_t *dt = (jl_datatype_t*)t;
    if (dt == jl_datatype_type || dt == jl_unionall_type || dt == jl_uniontype_type ||
        (dt->name == jl_type_typename && jl_has_free_typevars(t)))
        return 1;
    if (jl_is_tuple_type(t))
        for (size_t i = 0; i < jl_nparams(dt); i++)
            if (jl_type_has_kind(jl_tparam(dt, i)))
                return 1;
    return 0;
}

// The entries on which whether the set `yname` takes type values rests (`set_takes_type_values`): its entries
// for a type value and its entries of a set, followed into that set. Each narrows [*lo, *hi] around `world`.
static int value_entries_range(jl_typename_t *yname, size_t world, size_t *lo, size_t *hi, int depth) JL_NOTSAFEPOINT
{
    jl_genericmemory_t *index = jl_set_entries;
    jl_array_t *list = index == NULL ? NULL : (jl_array_t*)jl_eqtable_get(index, (jl_value_t*)yname, NULL);
    int found = 0;
    for (size_t i = 0; list != NULL && i < jl_array_nrows(list); i++) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i);
        if (en == NULL)
            continue;
        jl_value_t *mu = jl_unwrap_unionall(en->member);
        if (entry_for_value(en)) {
            narrow_by_entry(en, world, lo, hi);
            found = 1;
        }
        else if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->open_set && depth < 16) {
            if (value_entries_range(((jl_datatype_t*)mu)->name, world, lo, hi, depth + 1)) {
                narrow_by_entry(en, world, lo, hi);
                found = 1;
            }
        }
    }
    return found;
}

// The lower bounds of the type variables bound at a covariant place of a signature (the top, a tuple's element, a
// union's component, a `Vararg`'s element), but `Union{}`: the places where a membership changes which types are
// under the signature through a type the signature names that is no set (`h(::Ph{T}) where T >: S` takes
// `Ph{X}` once `S` joins `X`; compiler §5.5).
void jl_sig_lower_bounds(jl_value_t *t, arraylist_t *out, int depth) JL_NOTSAFEPOINT
{
    if (t == NULL || depth > 8)
        return;
    while (jl_is_unionall(t)) {
        jl_tvar_t *v = ((jl_unionall_t*)t)->var;
        if (v->lb != jl_bottom_type)
            arraylist_push(out, v->lb);
        t = ((jl_unionall_t*)t)->body;
    }
    if (jl_is_uniontype(t)) { // a union's nesting is no depth
        jl_sig_lower_bounds(((jl_uniontype_t*)t)->a, out, depth);
        jl_sig_lower_bounds(((jl_uniontype_t*)t)->b, out, depth);
    }
    else if (jl_is_vararg(t)) {
        jl_sig_lower_bounds(((jl_vararg_t*)t)->T, out, depth + 1);
    }
    else if (jl_is_tuple_type(t)) {
        for (size_t i = 0; i < jl_nparams(t); i++)
            jl_sig_lower_bounds(jl_tparam(t, i), out, depth + 1);
    }
}

// whether a lower bound of a signature (`jl_sig_lower_bounds`) holds membership entries; asked at each method a
// lookup visits, so it walks the places with no list and stops at the first
static int lower_bounds_have_memberships(jl_value_t *t, int depth) JL_NOTSAFEPOINT
{
    if (t == NULL || depth > 8)
        return 0;
    while (jl_is_unionall(t)) {
        jl_tvar_t *v = ((jl_unionall_t*)t)->var;
        if (v->lb != jl_bottom_type && jl_type_has_memberships(v->lb))
            return 1;
        t = ((jl_unionall_t*)t)->body;
    }
    if (jl_is_uniontype(t)) // a union's nesting is no depth
        return lower_bounds_have_memberships(((jl_uniontype_t*)t)->a, depth) ||
               lower_bounds_have_memberships(((jl_uniontype_t*)t)->b, depth);
    if (jl_is_vararg(t))
        return lower_bounds_have_memberships(((jl_vararg_t*)t)->T, depth + 1);
    if (jl_is_tuple_type(t)) {
        for (size_t i = 0; i < jl_nparams(t); i++) {
            jl_value_t *p = jl_tparam(t, i);
            if ((jl_is_unionall(p) || jl_is_uniontype(p) || jl_is_vararg(p) || jl_is_tuple_type(p)) &&
                lower_bounds_have_memberships(p, depth + 1))
                return 1;
        }
    }
    return 0;
}
JL_DLLEXPORT int jl_sig_lower_bounds_have_memberships(jl_value_t *sig) JL_NOTSAFEPOINT
{
    return lower_bounds_have_memberships(sig, 0);
}

JL_DLLEXPORT int jl_membership_world_range(jl_value_t *t, jl_value_t *sig, size_t world, size_t *lo, size_t *hi)
{
    if (world == 0)     // no range asked: whether `t` reaches an entry
        return jl_type_has_memberships(t);
    int found;
    size_t last = jl_atomic_load_acquire(&membership_last_change);
    if (world >= last) {
        // whether `t` reaches an entry at all is not asked: the callers ask only for a match at a
        // signature that names an open set, and starting its range here is sound either way
        if (*lo < last)
            *lo = last;
        found = 1;
    }
    else {
        arraylist_t seen;
        arraylist_new(&seen, 0);
        found = membership_range_visit(t, world, lo, hi, &seen);
        // The signature's lower bounds are the places where the answer rests on entries of a type the
        // signature names (`Ph{X} <: Ph{T} where T >: S` on `S`'s): they narrow the worlds too (§5.3).
        if (sig != NULL) {
            arraylist_t lbs;
            arraylist_new(&lbs, 0);
            jl_sig_lower_bounds(sig, &lbs, 0);
            for (size_t i = 0; i < lbs.len; i++)
                found |= membership_range_visit((jl_value_t*)lbs.items[i], world, lo, hi, &seen);
            arraylist_free(&lbs);
        }
        arraylist_free(&seen);
        // A kind meets a set where the set takes a type value (§4.10): the answer at a kind rests on the
        // set's entries for type values, which no type in `t` holds (they are on each value's TypeName). So
        // the worlds of a match at a kind against a method at a set, or of its absence, are those in which
        // the set's entries for type values are as they are in `world` (§5.3).
        if (sig != NULL && jl_type_has_kind(t)) {
            arraylist_t sets;
            arraylist_new(&sets, 0);
            open_sets_in(sig, &sets);
            for (size_t i = 0; i < sets.len; i++)
                found |= value_entries_range((jl_typename_t*)sets.items[i], world, lo, hi, 0);
            arraylist_free(&sets);
        }
    }
    return found;
}

// the TypeNames of the open sets that occur in t: through parameters, its own and its supertypes', unions, UnionAlls (a
// variable's lower and upper bound), varargs and an intersection's components
static void open_sets_in(jl_value_t *t, arraylist_t *out) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return;
    if (jl_is_unionall(t)) {
        open_sets_in(((jl_unionall_t*)t)->var->lb, out);
        open_sets_in(((jl_unionall_t*)t)->var->ub, out);
        open_sets_in(((jl_unionall_t*)t)->body, out);
        return;
    }
    if (jl_is_uniontype(t)) {
        open_sets_in(((jl_uniontype_t*)t)->a, out);
        open_sets_in(((jl_uniontype_t*)t)->b, out);
        return;
    }
    if (jl_is_vararg(t)) {
        open_sets_in(jl_unwrap_vararg(t), out);
        return;
    }
    if (!jl_is_datatype(t) || !((jl_datatype_t*)t)->has_open_set)
        return;
    jl_typename_t *tn = ((jl_datatype_t*)t)->name;
    if (tn->open_set) {
        size_t i;
        for (i = 0; i < out->len; i++)
            if (out->items[i] == tn)
                break;
        if (i == out->len)
            arraylist_push(out, tn);
    }
    for (jl_datatype_t *d = (jl_datatype_t*)t; d != NULL; d = jl_super_naming_set(d))
        for (size_t i = 0; i < jl_nparams(d); i++)
            open_sets_in(jl_tparam(d, i), out);
}

// the entries live in `world` on a TypeName reachable from t (through parameters, a variable's
// bounds, supertypes and entries' instances) whose set reaches one of `targets`
static void membership_entries_visit(jl_value_t *t, size_t world, arraylist_t *targets,
                                     arraylist_t *out, arraylist_t *seen) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return;
    if (jl_is_unionall(t)) {
        membership_entries_visit(((jl_unionall_t*)t)->var->lb, world, targets, out, seen);
        membership_entries_visit(((jl_unionall_t*)t)->var->ub, world, targets, out, seen);
        membership_entries_visit(((jl_unionall_t*)t)->body, world, targets, out, seen);
        return;
    }
    if (jl_is_uniontype(t)) {
        membership_entries_visit(((jl_uniontype_t*)t)->a, world, targets, out, seen);
        membership_entries_visit(((jl_uniontype_t*)t)->b, world, targets, out, seen);
        return;
    }
    if (jl_is_vararg(t)) {
        membership_entries_visit(jl_unwrap_vararg(t), world, targets, out, seen);
        return;
    }
    if (!jl_is_datatype(t))
        return;
    jl_datatype_t *dt = (jl_datatype_t*)t;
    for (size_t i = 0; i < jl_nparams(dt); i++)
        membership_entries_visit(jl_tparam(dt, i), world, targets, out, seen);
    for (jl_datatype_t *d = dt; d != NULL; d = next_with_entries(d)) {
        size_t i;
        for (i = 0; i < seen->len; i++)
            if (seen->items[i] == d->name)
                break;
        if (i < seen->len)
            continue;
        arraylist_push(seen, d->name);
        jl_svec_t *list = jl_typename_memberships(d->name);
        for (i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (!entry_live(en, world))
                continue;
            int relevant = 0;
            for (size_t k = 0; k < targets->len && !relevant; k++) {
                jl_typename_t *to = (jl_typename_t*)targets->items[k];
                relevant = en->set == to || jl_typename_reaches(en->set, to, world);
            }
            if (!relevant)
                continue;
            arraylist_push(out, en);
            membership_entries_visit(en->instance, world, targets, out, seen);
        }
    }
}

// The sets at which the bounds of the applications in `t` ask (`P{T}` with `P{E<:X}`: `X`), and those it names there: in its
// parameters, its supertypes and the fields of its declaration, as `ask_open_bounds` (jltypes.c) asks them. The types whose
// parameters it applies on the way go to `seen` (a field `Foo{Vector{T}}` asks of `Vector`).
static void asked_sets_in(jl_value_t *t, arraylist_t *out, arraylist_t *seen) JL_NOTSAFEPOINT
{
    if (t == NULL || !jl_applies_bounds(t, 0))
        return;
    for (; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        asked_sets_in(((jl_unionall_t*)t)->var->lb, out, seen);
        asked_sets_in(((jl_unionall_t*)t)->var->ub, out, seen);
    }
    if (jl_is_uniontype(t)) {
        asked_sets_in(((jl_uniontype_t*)t)->a, out, seen);
        asked_sets_in(((jl_uniontype_t*)t)->b, out, seen);
        return;
    }
    if (jl_is_vararg(t)) {
        asked_sets_in(((jl_vararg_t*)t)->T, out, seen);
        return;
    }
    if (!jl_is_datatype(t))
        return;
    for (size_t i = 0; i < seen->len; i++)
        if (seen->items[i] == (void*)t)
            return;
    arraylist_push(seen, t);
    jl_datatype_t *dt = (jl_datatype_t*)t;
    open_sets_in(dt->name->wrapper, out);
    open_sets_in(t, out);
    for (size_t i = 0; i < jl_nparams(dt); i++)
        asked_sets_in(jl_tparam(dt, i), out, seen);
    asked_sets_in((jl_value_t*)dt->super, out, seen);
    // (the declaration's own: a set that comes in by a parameter is named in `t`, and what is written is finite)
    jl_svec_t *fields = dt->name == jl_tuple_typename ? NULL : ((jl_datatype_t*)jl_unwrap_unionall(dt->name->wrapper))->types;
    for (size_t i = 0; fields != NULL && i < jl_svec_len(fields); i++)
        asked_sets_in(jl_svecref(fields, i), out, seen);
}

// Whether the instance of an entry asks a bound at the set `tn`
int jl_asks_at_set(jl_value_t *inst, jl_typename_t *tn) JL_NOTSAFEPOINT
{
    arraylist_t asked, seen;
    arraylist_new(&asked, 0);
    arraylist_new(&seen, 0);
    asked_sets_in(inst, &asked, &seen);
    int found = 0;
    for (size_t i = 0; i < asked.len && !found; i++)
        found = asked.items[i] == (void*)tn;
    arraylist_free(&asked);
    arraylist_free(&seen);
    return found;
}

// The entries a positive answer `S <: X` may rest on in `world` (compiler §3.1, §4.8): each
// entry live there, on a TypeName reachable from S or X, whose set reaches an open set that S or
// X names. A lower bound turns the question around: in `Ref{Y} <: Ref{T} where T >: Z` the walk
// asks `Z <: Y`, the member in X and the set in S; so both sides are read, both bounds of each
// variable. Inference records them in the code's record when it folds the answer, and bounds the
// code's worlds by theirs. Empty where neither side reaches one. An entry whose pattern is bounded by a set holds for S
// by others, at that set: `Vector{S} <: Q` by `Q Vector{T} where T<:R` rests on `S` in `R` too, at any depth. So does one whose
// instance asks a bound, in a field too (`Co{Node{T}} W{T}`).
JL_DLLEXPORT jl_value_t *jl_membership_entries_for(jl_value_t *S, jl_value_t *X, size_t world)
{
    arraylist_t targets, out, seen, asked;
    arraylist_new(&targets, 0);
    arraylist_new(&out, 0);
    arraylist_new(&seen, 0);
    arraylist_new(&asked, 0);
    open_sets_in(X, &targets);
    open_sets_in(S, &targets);
    for (size_t n = 0, na = 0; n < targets.len || na < asked.len; ) {
        n = targets.len;
        na = asked.len;
        out.len = seen.len = 0;
        membership_entries_visit(S, world, &targets, &out, &seen);
        membership_entries_visit(X, world, &targets, &out, &seen);
        for (size_t i = 0; i < na; i++)
            membership_entries_visit((jl_value_t*)asked.items[i], world, &targets, &out, &seen);
        for (size_t i = 0; i < out.len; i++) {
            open_sets_in(((jl_membership_t*)out.items[i])->member, &targets);
            asked_sets_in(((jl_membership_t*)out.items[i])->instance, &targets, &asked);
        }
    }
    jl_svec_t *r = jl_alloc_svec_uninit(out.len);
    for (size_t i = 0; i < out.len; i++)
        jl_svecset(r, i, (jl_value_t*)out.items[i]);
    arraylist_free(&targets);
    arraylist_free(&out);
    arraylist_free(&seen);
    arraylist_free(&asked);
    return (jl_value_t*)r;
}

// Subtyping by declared supertypes and parameters alone, for normal forms (compiler §4.9) and for what must hold
// whatever joins or leaves a set (compiler §5.5).
JL_DLLEXPORT int jl_subtype_declared(jl_value_t *a, jl_value_t *b)
{
    // (where neither names a set, no membership can matter: no set is under a plain type)
    if (!jl_has_open_set_in(a) && !jl_has_open_set_in(b))
        return jl_subtype(a, b);
    jl_declared_t last = declared_begin();
    int r = jl_subtype(a, b);
    declared_end(last);
    return r;
}

// forward-looking conservative predicate for the inference lattice and the
// compiler's negative folds (compiler §4.7, §4.8): could a future declaration make
// S (or something structurally inside it) a subtype of X? Conservatively true is
// always safe: its only job is refusing a negative fold. Never used by dispatch's
// match construction.
JL_DLLEXPORT int jl_could_join(jl_value_t *S, jl_value_t *X)
{
    jl_value_t *su = jl_unwrap_unionall(S);
    jl_value_t *xu = jl_unwrap_unionall(X);
    // a union could where one of its types could: split first, since an intersection asks each component of one type
    if (jl_is_uniontype(su))
        return jl_could_join(((jl_uniontype_t*)su)->a, X) || jl_could_join(((jl_uniontype_t*)su)->b, X);
    // an intersection (compiler §4.9): S could join All{Z, W} when it is in, or could join, each
    // component; All{X, Y} could join X' when some component could
    if (jl_is_all_type(xu)) {
        jl_value_t *tup = jl_tparam0(xu);
        if (!jl_is_tuple_type(tup))
            return 1;
        for (size_t i = 0; i < jl_nparams(tup); i++) {
            jl_value_t *c = jl_tparam(tup, i);
            if (!(jl_subtype(S, c) || jl_could_join(S, c)))
                return 0;
        }
        return 1;
    }
    if (jl_is_all_type(su)) {
        jl_value_t *tup = jl_tparam0(su);
        if (!jl_is_tuple_type(tup))
            return 1;
        for (size_t i = 0; i < jl_nparams(tup); i++)
            if (jl_could_join(jl_tparam(tup, i), X))
                return 1;
        return 0;
    }
    if (jl_is_uniontype(xu))
        return jl_could_join(S, ((jl_uniontype_t*)xu)->a) || jl_could_join(S, ((jl_uniontype_t*)xu)->b);
    if (!jl_is_datatype(su) || !jl_is_datatype(xu))
        return 1; // unknown shapes are conservative
    jl_datatype_t *sud = (jl_datatype_t*)su, *xud = (jl_datatype_t*)xu;
    if (xud->name->open_set && sud->name != xud->name) {
        if (sud->name == jl_datatype_type->name || sud->name == jl_type_typename ||
            sud->name == jl_unionall_type->name || sud->name == jl_uniontype_type->name)
            return 1; // type objects of every kind (`Dict` is a UnionAll): a later entry for Type{S}
                      // answers, whether S itself could join or not (`Type{X}` in X; compiler §4.10)
        // a differently-headed S could join the family later unless it is a Core kind
        return !sud->name->never_member;
    }
    // same open family (PS{Union{Baz,X2}} vs PS{X2}) falls through to the
    // parameter recursion below — it is conservative and catches membership flips
    // at parameter positions that the head rule would have short-circuited
    if (sud->name == xud->name && jl_nparams(su) != jl_nparams(xu))
        // two tuples of different lengths (a Vararg tail): the positions do not pair, so any set in
        // either may decide the answer
        return jl_has_open_set_in(su) || jl_has_open_set_in(xu);
    if (sud->name == xud->name && jl_nparams(su) == jl_nparams(xu)) {
        // inside a container a membership can flip the answer at a position
        // (Tuple{S} vs Tuple{X}); invariant parameters count too, since a union
        // inside one can collapse (Vector{Union{S,X}}). Per position.
        size_t i, np = jl_nparams(su);
        for (i = 0; i < np; i++) {
            jl_value_t *pi = jl_tparam(su, i), *qi = jl_tparam(xu, i);
            if (jl_is_vararg(pi))
                pi = jl_unwrap_vararg(pi);
            if (jl_is_vararg(qi))
                qi = jl_unwrap_vararg(qi);
            if (!jl_is_type(pi) || !jl_is_type(qi))
                return 1;
            if (jl_could_join(pi, qi))
                return 1;
        }
        return 0;
    }
    // a different head: S reaches X's type name only through its declared supertypes, which carry
    // S's parameters (`P{S} <: AP{<:X}` through `struct P{T} <: AP{T}`): the answer is the supertype's
    for (jl_datatype_t *d = sud->super; d != NULL && d != jl_any_type; d = d->super) {
        if (d->name == xud->name)
            return jl_could_join((jl_value_t*)d, (jl_value_t*)xud);
    }
    return 0;
}

// the caller found S <: X true — was that answer from an entry rather than the
// chain? anything it cannot resolve is 1 (refuse the fold). mirrors subtype's walk.
JL_DLLEXPORT int jl_subtype_via_membership(jl_value_t *S, jl_value_t *X)
{
    if (S == jl_bottom_type || X == (jl_value_t*)jl_any_type)
        return 0;
    if (jl_subtype_declared(S, X))
        return 0;
    jl_value_t *su = jl_unwrap_unionall(S);
    jl_value_t *xu = jl_unwrap_unionall(X);
    if (jl_is_all_type(su) || jl_is_all_type(xu))
        return 1; // an intersection's answer may come through an entry (compiler §4.9)
    if (!jl_is_datatype(su) || !jl_is_datatype(xu) || jl_is_uniontype(xu))
        return 1;
    if (jl_is_type_type(su) && ((jl_datatype_t*)xu)->name->open_set)
        return 1; // the induced Type{S} rule is always entry-answered
    if (jl_is_type_type(su) && jl_is_kind(xu))
        return 0; // a type value's kind is its own
    if (((jl_datatype_t*)su)->name == ((jl_datatype_t*)xu)->name && jl_nparams(su) != jl_nparams(xu))
        return 1; // two tuples of different lengths (a Vararg tail): the positions do not pair
    if (((jl_datatype_t*)su)->name == ((jl_datatype_t*)xu)->name && jl_nparams(su) == jl_nparams(xu)) {
        // the same container: the truth may come from a PARAMETER
        // (Tuple{Bar,Int} vs Tuple{SetB,Int} with Bar a declared member) — mirror
        // jl_could_join's per-position walk: 1 whenever any position could be
        // entry-derived or is unresolvable, 0 only when every parameter says chain
        size_t i, np = jl_nparams(su);
        for (i = 0; i < np; i++) {
            jl_value_t *pi = jl_tparam(su, i), *qi = jl_tparam(xu, i);
            if (jl_is_vararg(pi))
                pi = jl_unwrap_vararg(pi);
            if (jl_is_vararg(qi))
                qi = jl_unwrap_vararg(qi);
            if (!jl_is_type(pi) || !jl_is_type(qi))
                return 1;
            if (jl_subtype_via_membership(pi, qi))
                return 1;
        }
        return 0;
    }
    jl_datatype_t *xd = (jl_datatype_t*)su;
    while (xd != jl_any_type && xd->name != ((jl_datatype_t*)xu)->name) {
        if (xd->super == NULL)
            return 1;
        xd = xd->super;
    }
    if (xd == jl_any_type)
        return 1; // the chain missed: only an entry could say true
    // the chain reached X's type name: the declared supertype carries S's parameters
    // (`P{S} <: AP{<:X}` through `struct P{T} <: AP{T}`), whose answer may come from an entry
    return xd == (jl_datatype_t*)su ? 0 : jl_subtype_via_membership((jl_value_t*)xd, X);
}

// orientation-free pair relevance used by codegen (item 10e)
JL_DLLEXPORT int jl_membership_flip_possible(jl_value_t *a, jl_value_t *b)
{
    if (!jl_has_open_set_in(a) && !jl_has_open_set_in(b))
        return 0;
    return jl_could_join(a, b) || jl_could_join(b, a);
}

// Could a membership make the meet of `a` and `b` larger than `ti`, their meet in this world (compiler §4.8)? The meet of
// what could join is compared with it: `Vector{<:A}` is less than `Vector{<:Union{A,B}}` can have in `Vector{<:Q}`, while
// a meet that names the set holds whoever joins.
JL_DLLEXPORT int jl_meet_could_grow(jl_value_t *a, jl_value_t *b, jl_value_t *ti)
{
    if (ti == a || ti == b || (!jl_has_open_set_in(a) && !jl_has_open_set_in(b)))
        return 0;
    int last = jl_set_membership_could(1);
    jl_value_t *wide = jl_type_intersection(a, b);
    JL_GC_PUSH1(&wide);
    int grows = !jl_subtype(wide, ti);
    JL_GC_POP();
    jl_set_membership_could(last);
    return grows;
}

static int subtype_tuple_varargs(
    jl_vararg_t *vtx, jl_vararg_t *vty,
    jl_value_t *lastx, jl_value_t *lasty,
    size_t vx, size_t vy, size_t x_reps,
    jl_stenv_t *e, int param)
{
    jl_value_t *xp0 = jl_unwrap_vararg(vtx); jl_value_t *xp1 = jl_unwrap_vararg_num(vtx);
    jl_value_t *yp0 = jl_unwrap_vararg(vty); jl_value_t *yp1 = jl_unwrap_vararg_num(vty);

    jl_varbinding_t *xlv = NULL, *ylv = NULL;
    if (xp1 && jl_is_typevar(xp1))
        xlv = lookup(e, (jl_tvar_t*)xp1);
    if (yp1 && jl_is_typevar(yp1))
        ylv = lookup(e, (jl_tvar_t*)yp1);

    int8_t max_offsetx = xlv ? xlv->max_offset : 0;
    int8_t max_offsety = ylv ? ylv->max_offset : 0;

    jl_value_t *xl = xlv ? xlv->lb : xp1;
    jl_value_t *yl = ylv ? ylv->lb : yp1;

    if (!xp1) {
        // Unconstrained on the left, constrained on the right
        if (yl && jl_is_long(yl))
            return 0;
    }
    else {
        if (jl_is_long(xl)) {
            if (jl_unbox_long(xl) + 1 == vx) {
                // LHS is exhausted. We're a subtype if the RHS is either
                // exhausted as well or unbounded (in which case we need to
                // set it to 0).
                if (yl) {
                    if (jl_is_long(yl)) {
                        return jl_unbox_long(yl) + 1 == vy;
                    }
                } else {
                    // We can skip the subtype check, but we still
                    // need to make sure to constrain the length of y
                    // to 0.
                    goto constrain_length;
                }
            }
        }
    }
    {
        int x_same = vx > 1 || (lastx && obviously_egal(xp0, lastx));
        int y_same = vy > 1 || (lasty && obviously_egal(yp0, lasty));
        // keep track of number of consecutive identical subtyping
        x_reps = y_same && x_same ? x_reps + 1 : 1;
        if (x_reps > 2) {
            // an identical type on the left doesn't need to be compared to the same
            // element type on the right more than twice.
        }
        else if (x_same && e->Runions.depth == 0 && y_same &&
            !jl_has_free_typevars(xp0) && !jl_has_free_typevars(yp0)) {
            // fast path for repeated elements
        }
        else if ((e->Runions.depth == 0 ? !jl_has_free_typevars(xp0) : jl_is_concrete_type(xp0)) && !jl_has_free_typevars(yp0)) {
            // fast path for separable sub-formulas
            if (!subtype_fresh(xp0, yp0, e))
                return 0;
        }
        else {
            // in Vararg{T1} <: Vararg{T2}, need to check subtype twice to
            // simulate the possibility of multiple arguments, which is needed
            // to implement the diagonal rule correctly.
            if (!subtype(xp0, yp0, e, param)) return 0;
            if (x_reps < 2 && !subtype(xp0, yp0, e, 1)) return 0;
        }
    }
constrain_length:
    if (!yp1) {
        return 1;
    }
    if (!xp1) {
        jl_value_t *yl = yp1;
        jl_varbinding_t *ylv = NULL;
        if (jl_is_typevar(yl)) {
            ylv = lookup(e, (jl_tvar_t*)yl);
            if (ylv)
                yl = ylv->lb;
        }
        if (jl_is_long(yl)) {
            // The length of the x tuple is unconstrained, but the
            // length of the y tuple is now fixed (this could have happened
            // as a result of the subtype call above).
            return 0;
        }

        if (ylv) {
            if (ylv->depth0 != e->invdepth ||
                ylv->lb != jl_bottom_type ||
                ylv->ub != (jl_value_t *)jl_any_type)
                return 0;
            ylv->intvalued = 1;
        }
        // set lb to Any. Since `intvalued` is set, we'll interpret that
        // appropriately.
        e->invdepth++;
        int ans = subtype((jl_value_t*)jl_any_type, yp1, e, 2);
        if (ylv && !ylv->intersected)
            ylv->max_offset = max_offsety;
        e->invdepth--;
        return ans;
    }

    // Vararg{T,N} <: Vararg{T2,N2}; equate N and N2
    e->invdepth++;
    JL_GC_PUSH2(&xp1, &yp1);
    int ans;
    jl_varbinding_t *bxp1 = jl_is_typevar(xp1) ? lookup(e, (jl_tvar_t *)xp1) : NULL;
    jl_varbinding_t *byp1 = jl_is_typevar(yp1) ? lookup(e, (jl_tvar_t *)yp1) : NULL;
    if (bxp1) {
        if (bxp1->intvalued == 0)
            bxp1->intvalued = 1;
        assert(bxp1->lb); // make static analyzer happy
        if (jl_is_long(bxp1->lb))
            xp1 = bxp1->lb;
    }
    if (byp1) {
        if (byp1->intvalued == 0)
            byp1->intvalued = 1;
        assert(byp1->lb); // make static analyzer happy
        if (jl_is_long(byp1->lb))
            yp1 = byp1->lb;
    }
    if (jl_is_long(xp1) && jl_is_long(yp1))
        ans = jl_unbox_long(xp1) - vx == jl_unbox_long(yp1) - vy;
    else {
        if (jl_is_long(xp1) && vx != vy) {
            xp1 = jl_box_long(jl_unbox_long(xp1) + vy - vx);
            vx = vy;
        }
        if (jl_is_long(yp1) && vy != vx) {
            yp1 = jl_box_long(jl_unbox_long(yp1) + vx - vy);
            vy = vx;
        }
        assert(e->Loffset == 0);
        e->Loffset = vx - vy;
        ans = forall_exists_equal(xp1, yp1, e);
        assert(e->Loffset == vx - vy);
        e->Loffset = 0;
    }
    JL_GC_POP();
    if (ylv && !ylv->intersected)
        ylv->max_offset = max_offsety;
    if (xlv && !xlv->intersected)
        xlv->max_offset = max_offsetx;
    e->invdepth--;
    return ans;
}

static int subtype_tuple_tail(jl_datatype_t *xd, jl_datatype_t *yd, int8_t R, jl_stenv_t *e, int param)
{
    size_t lx = jl_nparams(xd);
    size_t ly = jl_nparams(yd);
    size_t i = 0, j = 0, vx = 0, vy = 0, x_reps = 1;
    jl_value_t *lastx = NULL, *lasty = NULL;
    jl_value_t *xi = NULL, *yi = NULL;

    for (;;) {
        if (i < lx) {
            xi = jl_tparam(xd, i);
            if (i == lx-1 && (vx || jl_is_vararg(xi))) {
                vx += 1;
            }
        }

        if (j < ly) {
            yi = jl_tparam(yd, j);
            if (j == ly-1 && (vy || jl_is_vararg(yi))) {
                vy += 1;
            }
        }

        if (i >= lx)
            break;

        int all_varargs = vx && vy;
        if (!all_varargs && vy == 1) {
            if (jl_unwrap_vararg(yi) == (jl_value_t*)jl_any_type) {
                // Tuple{...} <: Tuple{..., Vararg{Any, _}}
                // fast path all the type checks away
                xi = jl_tparam(xd, lx-1);
                if (jl_is_vararg(xi)) {
                    all_varargs = 1;
                    // count up to lx-2 rather than lx-1.
                    vy += lx - i - 1;
                    vx = 1;
                } else {
                    break;
                }
            }
        }

        if (all_varargs) {
            // Tuple{..., Vararg{xi, _}} <: Tuple{..., Vararg{yi, _}}
            return subtype_tuple_varargs(
                (jl_vararg_t*)xi,
                (jl_vararg_t*)yi,
                lastx, lasty,
                vx, vy, x_reps, e, param);
        }

        if (j >= ly)
            return !!vx;

        xi = vx ? jl_unwrap_vararg(xi) : xi;
        yi = vy ? jl_unwrap_vararg(yi) : yi;
        int x_same = vx > 1 || (lastx && obviously_egal(xi, lastx));
        int y_same = vy > 1 || (lasty && obviously_egal(yi, lasty));
        // keep track of number of consecutive identical subtyping
        x_reps = y_same && x_same ? x_reps + 1 : 1;
        if (x_reps > 2) {
            // an identical type on the left doesn't need to be compared to the same
            // element type on the right more than twice.
        }
        else if (x_same && e->Runions.depth == 0 &&
            ((y_same && !jl_has_free_typevars(xi) && !jl_has_free_typevars(yi)) ||
             (yi == lastx && !vx && vy && jl_is_concrete_type(xi)))) {
            // fast path for repeated elements
        }
        else if ((e->Runions.depth == 0 ? !jl_has_free_typevars(xi) : jl_is_concrete_type(xi)) && !jl_has_free_typevars(yi)) {
            // fast path for separable sub-formulas
            if (!subtype_fresh(xi, yi, e))
                return 0;
        }
        else if (!subtype(xi, yi, e, param)) {
            return 0;
        }
        lastx = xi; lasty = yi;
        if (i < lx-1 || !vx)
            i++;
        if (j < ly-1 || !vy)
            j++;
    }

    if (vy && !vx && lx+1 >= ly) {
        // in Tuple{...,tn} <: Tuple{...,Vararg{T,N}}, check (lx+1-ly) <: N
        if (!check_vararg_length(yi, lx+1-ly, e))
            return 0;
    }
    assert((lx + vx == ly + vy) || (vy && (lx >= (vx ? ly : (ly-1)))));
    return 1;
}

static int subtype_tuple(jl_datatype_t *xd, jl_datatype_t *yd, jl_stenv_t *e, int param)
{
    // Check tuple compatibility based on tuple length only (fastpath)
    size_t lx = jl_nparams(xd);
    size_t ly = jl_nparams(yd);

    if (lx == 0 && ly == 0)
        return 1;

    jl_vararg_kind_t vvx = JL_VARARG_NONE;
    jl_vararg_kind_t vvy = JL_VARARG_NONE;
    jl_varbinding_t *xbb = NULL;
    jl_value_t *xva = NULL, *yva = NULL;
    if (lx > 0) {
        xva = jl_tparam(xd, lx-1);
        vvx = jl_vararg_kind(xva);
        if (vvx == JL_VARARG_BOUND)
            xbb = lookup(e, (jl_tvar_t *)jl_unwrap_vararg_num(xva));
    }
    if (ly > 0) {
        yva = jl_tparam(yd, ly-1);
        vvy = jl_vararg_kind(yva);
    }
    if (vvx != JL_VARARG_NONE && vvx != JL_VARARG_INT &&
        (!xbb || !jl_is_long(xbb->lb))) {
        if (vvx == JL_VARARG_UNBOUND || (xbb && !xbb->existential)) {
            // Unbounded on the LHS, bounded on the RHS
            if (vvy == JL_VARARG_NONE || vvy == JL_VARARG_INT)
                return 0;
            else if (lx < ly) // Unbounded includes N == 0
                return 0;
        }
        else if (vvy == JL_VARARG_NONE && !check_vararg_length(xva, ly+1-lx, e)) {
            return 0;
        }
    }
    else {
        size_t nx = lx;
        if (vvx == JL_VARARG_INT)
            nx += jl_vararg_length(xva) - 1;
        else if (xbb && jl_is_long(xbb->lb))
            nx += jl_unbox_long(xbb->lb) - 1;
        else
            assert(vvx == JL_VARARG_NONE);
        size_t ny = ly;
        if (vvy == JL_VARARG_INT)
            ny += jl_vararg_length(yva) - 1;
        else if (vvy != JL_VARARG_NONE)
            ny -= 1;
        if (vvy == JL_VARARG_NONE || vvy == JL_VARARG_INT) {
            if (nx != ny)
                return 0;
        }
        else {
            if (ny > nx)
                return 0;
        }
    }

    param = (param == 0 ? 1 : param);
    int ans = subtype_tuple_tail(xd, yd, 0, e, param);
    return ans;
}

static int try_subtype_by_bounds(jl_value_t *a, jl_value_t *b, jl_stenv_t *e);
static int has_existential_typevar(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT;

// `param` means we are currently looking at a parameter of a type constructor
// (as opposed to being outside any type constructor, or comparing variable bounds).
// this is used to record the positions where type variables occur for the
// diagonal rule (record_var_occurrence).
// x <: All{Z, W}: x is a subtype of each component, in the same environment (compiler §4.9)
static int subtype_all_right(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    jl_value_t *tup = jl_tparam0(y);
    if (!jl_is_datatype(tup))
        return 0; // All{T} with T a variable: no components to ask
    for (size_t i = 0; i < jl_nparams(tup); i++)
        if (!subtype(x, jl_tparam(tup, i), e, param))
            return 0;
    return 1;
}

// All{X, Y} <: y: some component is a subtype of y (compiler §4.9). The component is chosen
// as an element of a Union on the right is, by the walk's decisions, so that the outer loop
// backtracks over the choice with the rest of the walk.
static int subtype_all_left(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    jl_value_t *tup = jl_tparam0(x);
    if (!jl_is_tuple_type(tup))
        return 0;
    size_t n = jl_nparams(tup), i = 0;
    while (i + 1 < n && pick_union_decision(e, 1))
        i++;
    return subtype(jl_tparam(tup, i), y, e, param);
}

static int subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    if (jl_is_uniontype(x)) {
        if (obviously_egal(x, y))
            return 1;
        if (e->Runions.depth == 0 && jl_is_typevar(y) && !jl_has_free_typevars(x)) {
            // Similar to fast path for repeated elements: if there have been no outer
            // unions on the right, and the right side is a typevar, then we can handle the
            // typevar first before picking a union element, under the theory that it may
            // be easy to match or reject this whole union in comparing and setting the lb
            // and ub of the variable binding, without needing to examine each element.
            // However, if x contains any free typevars, then each element with a free
            // typevar must be handled separately from the union of all elements without
            // free typevars, since the typevars presence might lead to those elements
            // getting eliminated (omit_bad_union) or degenerate (Union{Ptr{T}, Ptr}) or
            // combined (Union{T, S} where {T, S <: T}).
            jl_tvar_t *yvar = (jl_tvar_t *)y;
            jl_varbinding_t *yb = lookup(e, yvar);
            while (e->intersection && yb != NULL && yb->lb == yb->ub && jl_is_typevar(yb->lb)) {
                yvar = (jl_tvar_t *)yb->lb;
                yb = lookup(e, yvar);
            }
            // Note: `x <: ∃y` performs a local ∀-∃ check between `x` and `yb->ub`.
            // We need to ensure that there's no ∃ typevar as otherwise that check
            // might cause false alarm due to the accumulated env change.
            if (yb == NULL || !yb->existential || !has_existential_typevar(yb->ub, e))
                return subtype_var(yvar, x, e, 1, param);
        }
        x = pick_union_element(x, e, 0);
    }
    if (jl_is_uniontype(y)) {
        if (obviously_in_union(y, x))
            return 1;
        if (jl_is_unionall(x))
            return subtype_unionall(y, (jl_unionall_t*)x, e, 0, param);
        int ui = 1;
        if (jl_is_typevar(x)) {
            // The `convert(Type{T},T)` pattern, where T is a Union, required changing priority
            // of unions and vars: if matching `typevar <: union`, first try to match the whole
            // union against the variable before trying to take it apart to see if there are any
            // variables lurking inside.
            // note: for forall var, there's no need to split y if it has no free typevars.
            jl_varbinding_t *xx = lookup(e, (jl_tvar_t *)x);
            ui = ((xx && xx->existential) || jl_has_free_typevars(y)) && pick_union_decision(e, 1);
        }
        if (ui == 1)
            y = pick_union_element(y, e, 1);
    }
    if (jl_is_typevar(x)) {
        if (jl_is_typevar(y)) {
            if (x == y) return 1;
            jl_varbinding_t *xx = lookup(e, (jl_tvar_t*)x);
            jl_varbinding_t *yy = lookup(e, (jl_tvar_t*)y);
            jl_value_t *xub = xx ? xx->ub : ((jl_tvar_t*)x)->ub;
            jl_value_t *ylb = yy ? yy->lb : ((jl_tvar_t*)y)->lb;
            if (e->intersection) {
                jl_value_t *xlb = xx ? xx->lb : ((jl_tvar_t*)x)->lb;
                jl_value_t *yub = yy ? yy->ub : ((jl_tvar_t*)y)->ub;
                // find equivalence class for typevars during intersection
                if (xub == xlb && jl_is_typevar(xub))
                    return subtype(xub, y, e, param);
                if (yub == ylb && jl_is_typevar(yub))
                    return subtype(x, yub, e, param);
            }
            int xr = xx && xx->existential;  // treat free variables as "forall" (left)
            int yr = yy && yy->existential;
            if (xr) {
                if (yy) record_var_occurrence(yy, e, param);
                if (yr) {
                    record_var_occurrence(xx, e, param);
                    int trysub = e->intersection ? try_subtype_by_bounds(xx->lb, yy->ub, e) : 0;
                    return trysub || subtype(xx->lb, yy->ub, e, 0);
                }
                return var_lt((jl_tvar_t*)x, y, e, param);
            }
            else if (yr) {
                if (xx) record_var_occurrence(xx, e, param);
                return var_gt((jl_tvar_t*)y, x, e, param);
            }
            // check ∀x,y . x<:y
            // the bounds of left-side variables never change, and can only lead
            // to other left-side variables, so using || here is safe.
            return subtype(xub, y, e, param) || subtype(x, ylb, e, param);
        }
        if (jl_is_unionall(y)) {
            jl_varbinding_t *xb = lookup(e, (jl_tvar_t*)x);
            jl_value_t *xub = xb == NULL ? ((jl_tvar_t *)x)->ub : xb->ub;
            if ((xb == NULL ? !e->ignore_free : !xb->existential) && xub != y) {
                // We'd better unwrap `y::UnionAll` eagerly if `x` isa ∀-var.
                // This makes sure the following cases work correct:
                // 1) `∀T <: Union{∃S, SomeType{P}} where {P}`: `S == Any` ==> `S >: T`
                // 2) `∀T <: Union{∀T, SomeType{P}} where {P}`:
                // note: if xub == y we'd better try `subtype_var` as `subtype_left_var`
                // hit `==` based fast path.
                return subtype_unionall(x, (jl_unionall_t*)y, e, 1, param);
            }
        }
        return subtype_var((jl_tvar_t*)x, y, e, 0, param);
    }
    if (jl_is_typevar(y))
        return subtype_var((jl_tvar_t*)y, x, e, 1, param);
    if (y == (jl_value_t*)jl_any_type && !jl_has_free_typevars(x))
        return 1;
    if (x == jl_bottom_type && !jl_has_free_typevars(y))
        return 1;
    jl_value_t *ux = jl_unwrap_unionall(x);
    jl_value_t *uy = jl_unwrap_unionall(y);
    if ((x != ux || y != uy) && y != (jl_value_t*)jl_any_type && jl_is_datatype(ux) && jl_is_datatype(uy) &&
        !jl_is_type_type(ux) && !jl_is_all_type(ux) && !jl_is_all_type(uy)) {
        assert(ux);
        if (uy == (jl_value_t*)jl_any_type)
            return 1;
        jl_datatype_t *xd = (jl_datatype_t*)ux, *yd = (jl_datatype_t*)uy;
        while (xd != NULL && xd != jl_any_type && xd->name != yd->name) {
            xd = xd->super;
        }
        // a membership is answered below, where the walk has unwrapped both sides
        if (xd == jl_any_type && !yd->name->open_set)
            return 0;
    }
    // handle forall ("left") vars first
    if (jl_is_unionall(x)) {
        if (x == y && !(e->envidx < e->envsz))
            return 1;
        return subtype_unionall(y, (jl_unionall_t*)x, e, 0, param);
    }
    if (jl_is_unionall(y))
        return subtype_unionall(x, (jl_unionall_t*)y, e, 1, param);
    if (jl_is_datatype(x) && jl_is_datatype(y)) {
        if (x == y) return 1;
        if (y == (jl_value_t*)jl_any_type) return 1;
        // intersections (compiler §4.9): x <: All{Z, W} when x is a subtype of each component,
        // checked in the same environment as a tuple's parameters are; All{X, Y} <: y when some
        // component is a subtype of y
        // the wrapper Core.All (a variable for the components) takes the ordinary rule below
        if (jl_is_all_type(y) && jl_is_tuple_type(jl_tparam0(y)))
            return subtype_all_right(x, y, e, param);
        if (jl_is_all_type(x) && !(jl_is_all_type(y) && !jl_is_tuple_type(jl_tparam0(y))))
            return subtype_all_left(x, y, e, param);
        jl_datatype_t *xd = (jl_datatype_t*)x, *yd = (jl_datatype_t*)y;
        if (jl_is_type_type(x) && !jl_is_type_type(y)) {
            jl_value_t *tp0 = jl_tparam0(xd);
            if (!jl_is_typevar(tp0)) {
                // TODO this is not strictly correct, but we don't yet have any other way for
                // e.g. the argument `Int` to match a `::DataType` slot. Most correct would be:
                // Int isa DataType, Int isa Type{Int}, Type{Int} more specific than DataType,
                // !(Type{Int} <: DataType), !isleaftype(Type{Int}), because non-DataTypes can
                // be type-equal to `Int`.
                if (jl_typeof(tp0) == (jl_value_t*)yd)
                    return 1;
            }
            // a type value is a member of a set by an entry for Type{S} (compiler §4.10)
            if (yd->name->open_set)
                return subtype_membership(xd, y, e, param);
            return 0;
        }
        if (jl_is_type_type(y) && !jl_is_type_type(x) && x != (jl_value_t*)jl_typeofbottom_type) {
            jl_value_t *tp0 = jl_tparam0(yd);
            if (!jl_is_typevar(tp0) || !jl_is_kind(x))
                return 0;
            // DataType.super is special, so `DataType <: Type{T}` (T free) needs special handling.
            // The answer is true iff `T` has full bounds (as in `Type`), but this needs to
            // be checked at the same depth where `Type{T}` occurs --- the depth of the LHS
            // doesn't matter because it (e.g. `DataType`) doesn't actually contain the variable.
            int issub = subtype((jl_value_t*)jl_type_type, y, e, param);
            return issub;
        }
        while (xd != jl_any_type && xd->name != yd->name) {
            if (xd->super == NULL) {
                assert(xd->parameters && jl_is_typename(xd->name));
                jl_errorf("circular type parameter constraint in definition of %s", jl_symbol_name(xd->name->name));
            }
            xd = xd->super;
        }
        if (xd == jl_any_type) {
            // the chain missed: x's memberships are its other supertypes (compiler §4.5)
            if (yd->name->open_set)
                return subtype_membership((jl_datatype_t*)x, y, e, param);
            return 0;
        }
        if (xd->name == jl_tuple_typename)
            return subtype_tuple(xd, yd, e, param);
        size_t i, np = jl_nparams(xd);
        int ans = 1, made = xd->applies_open_bounds;
        e->invdepth++;
        for (i=0; i < np; i++) {
            jl_value_t *xi = jl_tparam(xd, i), *yi = jl_tparam(yd, i);
            e->made = made && jl_is_typevar(yi) ? xd : NULL;
            e->made_at = i;
            if (!(xi == yi || forall_exists_equal(xi, yi, e))) {
                ans = 0; break;
            }
        }
        e->made = NULL;
        e->invdepth--;
        return ans;
    }
    if (jl_is_type(y))
        return x == jl_bottom_type;
    if (jl_is_long(x) && jl_is_long(y))
        return jl_unbox_long(x) == jl_unbox_long(y) + e->Loffset;
    return jl_egal(x, y);
}

static int is_indefinite_length_tuple_type(jl_value_t *x)
{
    x = jl_unwrap_unionall(x);
    if (!jl_is_tuple_type(x))
        return 0;
    size_t n = jl_nparams(x);
    return n > 0 && jl_vararg_kind(jl_tparam(x, n-1)) == JL_VARARG_UNBOUND;
}

static int is_definite_length_tuple_type(jl_value_t *x)
{
    if (jl_is_typevar(x))
        x = ((jl_tvar_t*)x)->ub;
    x = jl_unwrap_unionall(x);
    if (!jl_is_tuple_type(x))
        return 0;
    size_t n = jl_nparams(x);
    if (n == 0)
        return 1;
    jl_vararg_kind_t k = jl_vararg_kind(jl_tparam(x, n-1));
    return k == JL_VARARG_NONE || k == JL_VARARG_INT;
}

static int is_existential_typevar(jl_value_t *x, jl_stenv_t *e)
{
    if (!jl_is_typevar(x))
        return 0;
    jl_varbinding_t *vb = lookup(e, (jl_tvar_t *)x);
    return vb && vb->existential;
}

static int has_existential_typevar(jl_value_t *x, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    jl_typeenv_t *env = NULL;
    jl_varbinding_t *v = e->vars;
    while (v != NULL) {
        if (v->existential) {
            jl_typeenv_t *newenv = (jl_typeenv_t*)alloca(sizeof(jl_typeenv_t));
            newenv->var = v->var;
            newenv->val = NULL;
            newenv->prev = env;
            env = newenv;
        }
        v = v->prev;
    }
    return env != NULL && jl_has_bound_typevars(x, env);
}

static int forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param);

static int local_forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param, int limit_slow)
{
    int16_t oldRmore = e->Runions.more;
    int sub;
    // fast-path for #49857
    if (obviously_in_union(y, x))
        return 1;
    int kindx = !jl_has_free_typevars(x);
    int kindy = !jl_has_free_typevars(y);
    if (kindx && kindy)
        return subtype_fresh(x, y, e);
    int has_exists = (!kindx && has_existential_typevar(x, e)) ||
                     (!kindy && has_existential_typevar(y, e));
    if (!has_exists) {
        // We can use ∀_∃_subtype safely for ∃ free inputs.
        // This helps to save some bits in union stack.
        jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
        e->Lunions.used = e->Runions.used = 0;
        e->Lunions.depth = e->Runions.depth = 0;
        e->Lunions.more = e->Runions.more = 0;
        sub = forall_exists_subtype(x, y, e, param);
        pop_unionstate(&e->Runions, &oldRunions);
        return sub;
    }
    if (is_existential_typevar(x, e) != is_existential_typevar(y, e)) {
        e->Lunions.used = 0;
        while (1) {
            e->Lunions.more = 0;
            e->Lunions.depth = 0;
            sub = subtype(x, y, e, param);
            if (!sub || !next_union_state(e, 0))
                break;
        }
        return sub;
    }
    if (limit_slow == -1)
        limit_slow = kindx || kindy;
    jl_savedenv_t se;
    save_env(e, &se, 1);
    int count, limited = 0, ini_count = 0;
    jl_saved_unionstate_t latestLunions = {0, 0, 0, NULL};
    while (1) {
        count = ini_count;
        if (ini_count == 0)
            e->Lunions.used = 0;
        else
            pop_unionstate(&e->Lunions, &latestLunions);
        while (1) {
            e->Lunions.more = 0;
            e->Lunions.depth = 0;
            if (count < 4) count++;
            sub = subtype(x, y, e, param);
            if (limit_slow && count == 4)
                limited = 1;
            if (!sub || !next_union_state(e, 0))
                break;
            if (limited || e->Runions.more == oldRmore) {
                // re-save env and freeze the ∃decision for previous ∀Union
                ini_count = count;
                push_unionstate(&latestLunions, &e->Lunions);
                re_save_env(e, &se, 1);
                e->Runions.more = oldRmore;
            }
        }
        if (sub || e->Runions.more == oldRmore)
            break;
        assert(e->Runions.more > oldRmore);
        next_union_state(e, 1);
        restore_env(e, &se, 1); // also restore Rdepth here
        e->Runions.more = oldRmore;
    }
    if (!sub)
        assert(e->Runions.more == oldRmore);
    else if (e->Runions.more > oldRmore && (limited || env_unchanged(e, &se)))
        // Ignore the rest ∃Union decisions if env is unchanged/limited.
        // As otherwise it might cause combinatorial explosion without making any difference to the result.
        e->Runions.more = oldRmore;
    free_env(&se);
    return sub;
}

static int equal_var(jl_tvar_t *v, jl_value_t *x, jl_stenv_t *e)
{
    assert(e->Loffset == 0);
    // Theoretically bounds change would be merged for union inputs.
    // But intersection is not happy as splitting helps to avoid circular env.
    assert(!e->intersection || !jl_is_uniontype(x));
    jl_varbinding_t *vb = lookup(e, v);
    if (e->intersection && vb != NULL && vb->lb == vb->ub && jl_is_typevar(vb->lb))
        return equal_var((jl_tvar_t *)vb->lb, x, e);
    jl_datatype_t *made = e->made; // (for this variable: a question on the way is about another)
    e->made = NULL;
    // an invariant position met before gave the variable its one value: another one asks for the same declared type
    int fixed = vb != NULL && vb->existential && !e->intersection && vb->occurs_inv && obviously_egal(vb->lb, vb->ub);
    record_var_occurrence(vb, e, 2);
    if (vb == NULL)
        return e->ignore_free || (
            local_forall_exists_subtype(x, v->lb, e, 2, !jl_has_free_typevars(x)) &&
            local_forall_exists_subtype(v->ub, x, e, 0, 0));
    if (!vb->existential)
        return local_forall_exists_subtype(x, vb->lb, e, 2, !jl_has_free_typevars(x)) &&
               local_forall_exists_subtype(vb->ub, x, e, 0, 0);
    if (made == NULL && !given_holds(vb, e))
        return 0;
    if (vb->lb == x)
        return var_lt(v, x, e, 0);
    if (fixed && (jl_has_open_set_in(x) || jl_has_open_set_in(vb->ub)) && !jl_has_free_typevars(x) && !jl_has_free_typevars(vb->ub))
        return jl_types_equal(vb->ub, x);
    if (made != NULL && !fixed && meets_by_making(vb, x, made, e->made_at, e))
        return 1;
    if (!subtype_ccheck(x, vb->ub, e, vb))
        return 0;
    jl_value_t *lb = simple_join(vb->lb, x);
    JL_GC_PUSH1(&lb);
    if (!e->intersection || !jl_is_typevar(lb) || !reachable_var(lb, v, e))
        vb->lb = lb;
    JL_GC_POP();
    int fixes = jl_has_open_set_in(x) && (!e->intersection || !reachable_var(x, v, e));
    if (vb->ub == x) {
        if (fixes)
            vb->lb = x;
        return 1;
    }
    if (!subtype_ccheck(vb->lb, x, e, vb))
        return 0;
    // skip `simple_meet` here as we have proven `x <: vb->ub`
    if (!e->intersection || !reachable_var(x, v, e))
        vb->ub = x;
    // the variable is `x`: a lower bound met before, under `x` through a membership, adds nothing to it (as in `var_gt`)
    if (fixes)
        vb->lb = x;
    return 1;
}

static int forall_exists_equal_(jl_value_t *x, jl_value_t *y, jl_stenv_t *e);

// A variable declared between X and X stands for X alone, in an invariant position too: the types between X and X by memberships
// (`Union{X, S}`, with S in X) are not X by their declared structure, and `Vector{T} where X<:T<:X` is `Vector{X}`. Without a
// set in X, the declared types leave only X between X and X.
static jl_value_t *one_type(jl_value_t *v JL_PROPAGATES_ROOT, jl_stenv_t *e)
{
    if (!jl_is_typevar(v) || e->intersection)
        return v;
    jl_tvar_t *tv = (jl_tvar_t*)v;
    if (tv->lb == jl_bottom_type || !jl_has_open_set_in(tv->ub))
        return v;
    if (!obviously_egal(tv->lb, tv->ub) && // (two spellings of one type: `Vector{<:X}`)
        (jl_has_free_typevars(tv->lb) || jl_has_free_typevars(tv->ub) || !jl_types_equal(tv->lb, tv->ub)))
        return v;
    record_var_occurrence(lookup(e, tv), e, 2);
    return tv->ub;
}

// The equality of an invariant parameter (compiler §4.5): two types are equal where they are equal
// by their declared structure, so no membership entry is consulted inside it. A variable's bound
// asked on the way is a subtype question (subtype_ccheck).
static int forall_exists_equal(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    x = one_type(x, e);
    y = one_type(y, e);
    if (obviously_egal(x, y)) return 1;
    int depth = e->noentry_depth;
    if (e->noentry++ == 0)
        e->noentry_depth = e->invdepth;
    int ans = forall_exists_equal_(x, y, e);
    e->noentry--;
    e->noentry_depth = depth;
    return ans;
}

static int forall_exists_equal_(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{

    if ((is_indefinite_length_tuple_type(x) && is_definite_length_tuple_type(y)) ||
        (is_definite_length_tuple_type(x) && is_indefinite_length_tuple_type(y)))
        return 0;

    if (jl_is_datatype(x) && jl_is_datatype(y)) {
        // Fastpath for nested constructor. Skip the unneeded `>:` check.
        // Note: since there is no changes to the environment or union stack implied by `x` or `y`, this will simply forward to calling
        // `forall_exists_equal(xi, yi, e)` on each parameter `(xi, yi)` of `(x, y)`,
        // which means this subtype call will give the same result for `subtype(x, y)` and `subtype(y, x)`.
        jl_datatype_t *xd = (jl_datatype_t*)x, *yd = (jl_datatype_t*)y;
        if (xd->name != yd->name)
            return 0;
        if (xd->name != jl_tuple_typename)
            return subtype(x, y, e, 2);
    }

    if ((jl_is_uniontype(x) && jl_is_uniontype(y))) {
        // For 2 unions, first try a more efficient greedy algorithm that compares the unions
        // componentwise. If failed, `exists_subtype` would memorize that this branch should be skipped.
        // Note: this is valid because the normal path checks `>:` locally.
        if (pick_union_decision(e, 1) == 0) {
            return forall_exists_equal(((jl_uniontype_t *)x)->a, ((jl_uniontype_t *)y)->a, e) &&
                   forall_exists_equal(((jl_uniontype_t *)x)->b, ((jl_uniontype_t *)y)->b, e);
        }
    }

    if (e->Loffset == 0 && jl_is_typevar(y) && jl_is_type(x) && (!e->intersection || !jl_is_uniontype(x))) {
        // Fastpath for Type == TypeVar.
        // Avoid duplicated `<:` check between adjacent `var_gt` and `var_lt`
        return equal_var((jl_tvar_t *)y, x, e);
    }
    e->made = NULL;

    jl_saved_unionstate_t oldLunions; push_unionstate(&oldLunions, &e->Lunions);

    int sub = local_forall_exists_subtype(x, y, e, 2, -1);
    if (sub) {
        flip_offset(e);
        sub = local_forall_exists_subtype(y, x, e, 0, 0);
        flip_offset(e);
    }
    pop_unionstate(&e->Lunions, &oldLunions);
    return sub;
}

static int exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, jl_savedenv_t *se, int param)
{
    e->Runions.used = 0;
    while (1) {
        e->Runions.depth = 0;
        e->Runions.more = 0;
        e->Lunions.depth = 0;
        e->Lunions.more = 0;
        if (subtype(x, y, e, param))
            return 1;
        if (next_union_state(e, 1)) {
            // We preserve `envout` here as `subtype_unionall` needs previous assigned env values.
            int oldidx = e->envidx;
            e->envidx = e->envsz;
            restore_env(e, se, 1);
            e->envidx = oldidx;
        }
        else {
            restore_env(e, se, 1);
            return 0;
        }
    }
}

static int forall_exists_subtype(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    // The depth recursion has the following shape, after simplification:
    // ∀₁
    //   ∃₁
    assert(e->Runions.depth == 0);
    assert(e->Lunions.depth == 0);
    jl_savedenv_t se;
    save_env(e, &se, 1);

    e->Lunions.used = 0;
    int sub;
    while (1) {
        sub = exists_subtype(x, y, e, &se, param);
        if (!sub || !next_union_state(e, 0))
            break;
        re_save_env(e, &se, 1);
    }

    free_env(&se);
    return sub;
}

static void init_stenv(jl_stenv_t *e, jl_value_t **env, int envsz)
{
    e->vars = NULL;
    e->envsz = envsz;
    e->envout = env;
    if (envsz) {
        assert(env != NULL);
        memset(env, 0, envsz*sizeof(void*));
    }
    e->envidx = 0;
    e->invdepth = 0;
    e->ignore_free = 0;
    e->intersection = 0;
    e->emptiness_only = 0;
    e->triangular = 0;
    e->Loffset = 0;
    e->noentry = 0;
    e->noentry_depth = 0;
    e->entryinst = 0;
    e->made = NULL;
    e->made_at = 0;
    e->giving = NULL;
    e->Lunions.depth = 0;      e->Runions.depth = 0;
    e->Lunions.more = 0;       e->Runions.more = 0;
    e->Lunions.used = 0;       e->Runions.used = 0;
    e->Lunions.stack.next = NULL;
    e->Runions.stack.next = NULL;
}

// subtyping entry points

JL_DLLEXPORT int jl_subtype_env_size(jl_value_t *t)
{
    int sz = 0;
    while (jl_is_unionall(t)) {
        sz++;
        t = ((jl_unionall_t*)t)->body;
    }
    return sz;
}

// compute the minimum bound on the number of concrete types that are subtypes of `t`
// returns 0, 1, or many (2+)
static int concrete_min(jl_value_t *t)
{
    if (jl_is_unionall(t))
        t = jl_unwrap_unionall(t);
    if (t == (jl_value_t*)jl_bottom_type)
        return 1;
    if (jl_is_datatype(t)) {
        if (jl_is_type_type(t))
            return 0; // Type{T} may have the concrete supertype `typeof(T)`, so don't try to handle them here
        return jl_is_concrete_type(t) ? 1 : 2;
    }
    if (jl_is_vararg(t))
        return 0;
    if (jl_is_typevar(t))
        return 0; // could be 0 or more, since we didn't track if it was unbound
    if (jl_is_uniontype(t)) {
        int count = concrete_min(((jl_uniontype_t*)t)->a);
        if (count > 1)
            return count;
        return count + concrete_min(((jl_uniontype_t*)t)->b);
    }
    assert(!jl_is_kind(t));
    return 1; // a non-Type is also considered concrete
}

static jl_value_t *find_var_body(jl_value_t *t, jl_tvar_t *v)
{
    if (jl_is_unionall(t)) {
        if (((jl_unionall_t*)t)->var == v)
            return ((jl_unionall_t*)t)->body;
        jl_value_t *b = find_var_body(((jl_unionall_t*)t)->var->lb, v);
        if (b) return b;
        b = find_var_body(((jl_unionall_t*)t)->var->ub, v);
        if (b) return b;
        return find_var_body(((jl_unionall_t*)t)->body, v);
    }
    else if (jl_is_uniontype(t)) {
        jl_value_t *b = find_var_body(((jl_uniontype_t*)t)->a, v);
        if (b) return b;
        return find_var_body(((jl_uniontype_t*)t)->b, v);
    }
    else if (jl_is_vararg(t)) {
        jl_vararg_t *vm = (jl_vararg_t *)t;
        if (vm->T) {
            jl_value_t *b = find_var_body(vm->T, v);
            if (b) return b;
            if (vm->N) {
                return find_var_body(vm->N, v);
            }
        }
    }
    else if (jl_is_datatype(t)) {
        size_t i;
        for (i=0; i < jl_nparams(t); i++) {
            jl_value_t *b = find_var_body(jl_tparam(t, i), v);
            if (b)
                return b;
        }
    }
    return NULL;
}

// quickly compute if x seems like a possible subtype of y
// especially optimized for x isa concrete type
// returns true if it could be easily determined, with the result in subtype
// the approximation widens typevar bounds under the assumption they are bound
// in the immediate caller--the caller must be conservative in handling the result
static int obvious_subtype(jl_value_t *x, jl_value_t *y, jl_value_t *y0, int *subtype)
{
    if (x == y || y == (jl_value_t*)jl_any_type) {
        *subtype = 1;
        return 1;
    }
    while (jl_is_unionall(x)) {
        if (!jl_is_unionall(y)) {
            if (obvious_subtype(jl_unwrap_unionall(x), y, y0, subtype) && !*subtype)
                return 1;
            return 0;
        }
        x = ((jl_unionall_t*)x)->body;
        y = ((jl_unionall_t*)y)->body;
    }
    if (jl_is_unionall(y))
        y = jl_unwrap_unionall(y);
    if (x == (jl_value_t*)jl_typeofbottom_type->super)
        x = (jl_value_t*)jl_typeofbottom_type; // supertype(typeof(Union{})) is equal to, although distinct from, itself
    if (y == (jl_value_t*)jl_typeofbottom_type->super)
        y = (jl_value_t*)jl_typeofbottom_type; // supertype(typeof(Union{})) is equal to, although distinct from, itself
    if (x == y || y == (jl_value_t*)jl_any_type) {
        *subtype = 1;
        return 1;
    }
    if (jl_is_typevar(x)) {
        if (((jl_tvar_t*)x)->lb != (jl_value_t*)jl_bottom_type)
            return 0;
        if (obvious_subtype(((jl_tvar_t*)x)->ub, y, y0, subtype) && *subtype)
            return 1;
        return 0;
    }
    if (jl_is_typevar(y)) {
        if (((jl_tvar_t*)y)->lb != (jl_value_t*)jl_bottom_type)
            return 0;
        if (obvious_subtype(x, ((jl_tvar_t*)y)->ub, y0, subtype) && !*subtype)
            return 1;
        return 0;
    }
    if (x == (jl_value_t*)jl_bottom_type) {
        *subtype = 1;
        return 1;
    }
    if (y == (jl_value_t*)jl_bottom_type) {
        *subtype = 0;
        return 1;
    }
    if (jl_is_vararg(x)) {
        if (!jl_is_vararg(y)) {
            *subtype = 0;
            return 1;
        }
        return 0;
    }
    if (!jl_is_type(x) || !jl_is_type(y)) {
        *subtype = jl_egal(x, y);
        return 1;
    }
    // x and y are unwrapped here: an intersection takes the full walk (compiler §4.9)
    if (jl_is_all_type(x) || jl_is_all_type(y))
        return 0;
    if (jl_is_uniontype(x)) {
        // TODO: consider handling more LHS unions, being wary of covariance
        if (obvious_subtype(((jl_uniontype_t*)x)->a, y, y0, subtype) && *subtype) {
            if (obvious_subtype(((jl_uniontype_t*)x)->b, y, y0, subtype) && *subtype)
                return 1;
        }
        //if (obvious_subtype(((jl_uniontype_t*)x)->a, y, y0, subtype)) {
        //    if (!*subtype)
        //        return 1;
        //    if (obvious_subtype(((jl_uniontype_t*)x)->b, y, y0, subtype))
        //        return 1;
        //}
        //else if (obvious_subtype(((jl_uniontype_t*)x)->b, y, y0, subtype)) {
        //    if (!*subtype)
        //        return 1;
        //}
        return 0;
    }
    if (jl_is_uniontype(y)) {
        if (obvious_subtype(x, ((jl_uniontype_t*)y)->a, y0, subtype)) {
            if (*subtype)
                return 1;
            if (obvious_subtype(x, ((jl_uniontype_t*)y)->b, y0, subtype))
                return 1;
        }
        else if (obvious_subtype(x, ((jl_uniontype_t*)y)->b, y0, subtype)) {
            if (*subtype)
                return 1;
        }
        return 0;
    }
    if (x == (jl_value_t*)jl_any_type) {
        *subtype = 0;
        return 1;
    }
    if (jl_is_datatype(y)) {
        int istuple = (((jl_datatype_t*)y)->name == jl_tuple_typename);
        int iscov = istuple;
        // TODO: this would be a nice fast-path to have, unfortunately,
        //       datatype allocation fails to correctly hash-cons them
        //       and the subtyping tests include tests for this case
        //if (!iscov && ((jl_datatype_t*)y)->isconcretetype && !jl_is_type_type(x)) {
        //    *subtype = 0;
        //    return 1;
        //}
        if (jl_is_datatype(x)) {
            // Weaker version of above, but runs into the same problem
            //if (((jl_datatype_t*)x)->isconcretetype && ((jl_datatype_t*)y)->isconcretetype && (!istuple || !istuple_x)) {
            //    *subtype = 0;
            //    return 1;
            //}
            int uncertain = 0;
            if (((jl_datatype_t*)x)->name != ((jl_datatype_t*)y)->name) {
                if (jl_is_type_type(x) && jl_is_kind(y)) {
                    jl_value_t *t0 = jl_tparam0(x);
                    if (jl_is_typevar(t0))
                        return 0;
                    *subtype = jl_typeof(t0) == y;
                    return 1;
                }
                if (jl_is_type_type(y)) {
                    jl_value_t *t0 = jl_tparam0(y);
                    assert(!jl_is_type_type(x));
                    if (jl_is_kind(x) && jl_is_typevar(t0))
                        return 0;
                    *subtype = 0;
                    return 1;
                }
                jl_datatype_t *temp = (jl_datatype_t*)x;
                while (temp->name != ((jl_datatype_t*)y)->name) {
                    temp = temp->super;
                    if (temp == NULL) // invalid state during type declaration
                        return 0;
                    if (temp == jl_any_type) {
                        // a membership can still relate the pair: abstain so the
                        // full subtype walks the entries, unless no entry of x's
                        // can lead to y (with free variables in x, abstain)
                        jl_datatype_t *ydd = (jl_datatype_t*)y;
                        if (ydd->name->open_set && !((jl_datatype_t*)x)->name->never_member &&
                            (((jl_datatype_t*)x)->hasfreetypevars ||
                             membership_may_reach((jl_datatype_t*)x, ydd->name)))
                            return 0;
                        *subtype = 0;
                        return 1;
                    }
                }
                if (obvious_subtype((jl_value_t*)temp, y, y0, subtype) && *subtype)
                    return 1;
                return 0;
            }
            if (!iscov && !((jl_datatype_t*)x)->hasfreetypevars && !jl_is_unionall(((jl_datatype_t*)x)->name->wrapper)) {
                // by transitivity, if `wrapper <: y`, then `x <: y` if x is a leaf type of its name
                // (a wrapper with variables never says so, and its bounds would ask a membership)
                if (obvious_subtype(((jl_datatype_t*)x)->name->wrapper, y, y0, subtype) && *subtype)
                    return 1;
            }
            int i, npx = jl_nparams(x), npy = jl_nparams(y);
            jl_vararg_kind_t vx = JL_VARARG_NONE;
            jl_vararg_kind_t vy = JL_VARARG_NONE;
            jl_value_t *vxt = NULL;
            int nparams_expanded_x = npx;
            int nparams_expanded_y = npy;
            if (istuple) {
                if (npx > 0) {
                    jl_value_t *xva = jl_tparam(x, npx - 1);
                    vx = jl_vararg_kind(xva);
                    if (vx != JL_VARARG_NONE) {
                        vxt = jl_unwrap_vararg(xva);
                        nparams_expanded_x -= 1;
                        if (vx == JL_VARARG_INT)
                            nparams_expanded_x += jl_vararg_length(xva);
                    }
                }
                if (npy > 0) {
                    jl_value_t *yva = jl_tparam(y, npy - 1);
                    vy = jl_vararg_kind(yva);
                    if (vy != JL_VARARG_NONE) {
                        nparams_expanded_y -= 1;
                        if (vy == JL_VARARG_INT)
                            nparams_expanded_y += jl_vararg_length(yva);
                    }
                }
                // if the nparams aren't equal, or at least one of them is a typevar (uncertain), they may be obviously disjoint
                if (nparams_expanded_x != nparams_expanded_y || (vx != JL_VARARG_NONE && vx != JL_VARARG_INT) || (vy != JL_VARARG_NONE && vy != JL_VARARG_INT)) {
                    // we have a stronger bound on x if:
                    if (vy == JL_VARARG_NONE || vy == JL_VARARG_INT) { // the bound on y is certain
                        if (vx == JL_VARARG_NONE || vx == JL_VARARG_INT || vx == JL_VARARG_UNBOUND || // and the bound on x is also certain
                            nparams_expanded_x > nparams_expanded_y || npx > nparams_expanded_y) { // or x is unknown, but definitely longer than y
                            *subtype = 0;
                            return 1; // number of fixed parameters in x are more than declared in y
                        }
                    }
                    if (nparams_expanded_x < nparams_expanded_y) {
                        *subtype = 0;
                        return 1; // number of fixed parameters in x could be fewer than in y
                    }
                    uncertain = 1;
                }
            }
            else if (npx != npy) {
                *subtype = 0;
                return 1;
            }

            // inspect the fixed parameters in y against x
            for (i = 0; i < npy - (vy == JL_VARARG_NONE ? 0 : 1); i++) {
                jl_value_t *a = i >= (npx - (vx == JL_VARARG_NONE ? 0 : 1)) ? vxt : jl_tparam(x, i);
                jl_value_t *b = jl_tparam(y, i);
                if (iscov || jl_is_typevar(b)) {
                    if (obvious_subtype(a, b, y0, subtype)) {
                        // (a bound of `b` at an open set may be given by `x`: the walk asks it)
                        if (!*subtype && (iscov || !((jl_datatype_t*)x)->applies_open_bounds || made_bound((jl_datatype_t*)x, i, 1) == NULL))
                            return 1;
                        if (jl_has_free_typevars(b)) // b is actually more constrained that this
                            uncertain = 1;
                    }
                    else {
                        uncertain = 1;
                    }
                }
                else {
                    if (!obviously_egal(a, b)) {
                        if (obvious_subtype(a, b, y0, subtype)) {
                            if (!*subtype)
                                return 1;
                            if (jl_has_free_typevars(b)) // b is actually more constrained that this
                                uncertain = 1;
                        }
                        else {
                            uncertain = 1;
                        }
                        if (!jl_has_free_typevars(b) && obvious_subtype(b, a, y0, subtype)) {
                            if (!*subtype)
                                return 1;
                            if (jl_has_free_typevars(a)) // a is actually more constrained that this
                                uncertain = 1;
                        }
                        else {
                            uncertain = 1;
                        }
                    }
                }
            }
            if (i < nparams_expanded_x) {
                // there are elements left in x (possibly just a Vararg), check them against the Vararg tail of y too
                assert(vy != JL_VARARG_NONE && istuple && iscov);
                jl_value_t *a1 = (vx != JL_VARARG_NONE && i >= npx - 1) ? vxt : jl_tparam(x, i);
                jl_value_t *b = jl_unwrap_vararg(jl_tparam(y, i));
                if (jl_is_typevar(b)) {
                    jl_value_t *body = find_var_body(y0, (jl_tvar_t*)b);
                    if (body == NULL)
                        body = y0;
                    if (var_occurs_invariant(body, (jl_tvar_t*)b))
                        return 0;
                }
                if (nparams_expanded_x > npy && jl_is_typevar(b) && is_leaf_typevar((jl_tvar_t *)b) && concrete_min(a1) > 1) {
                    // diagonal rule for 2 or more elements: they must all be concrete on the LHS
                    *subtype = 0;
                    return 1;
                }
                jl_value_t *a1u = jl_unwrap_unionall(a1);
                if (jl_is_type_type(a1u) && jl_is_type(jl_tparam0(a1u))) {
                    a1 = jl_typeof(jl_tparam0(a1u));
                }
                for (; i < nparams_expanded_x; i++) {
                    jl_value_t *a = (vx != JL_VARARG_NONE && i >= npx - 1) ? vxt : jl_tparam(x, i);
                    if (i > npy && jl_is_typevar(b) && is_leaf_typevar((jl_tvar_t *)b)) { // i == npy implies a == a1
                        // diagonal rule: all the later parameters are also constrained to be type-equal to the first
                        jl_value_t *a2 = a;
                        jl_value_t *au = jl_unwrap_unionall(a);
                        if (jl_is_type_type(au) && jl_is_type(jl_tparam0(au))) {
                            // if a is exactly Type{T}, then use the concrete typeof(T) instead here
                            a2 = jl_typeof(jl_tparam0(au));
                        }
                        if (!obviously_egal(a1, a2)) {
                            if (obvious_subtype(a2, a1, y0, subtype)) {
                                if (!*subtype)
                                    return 1;
                                if (jl_has_free_typevars(a1)) // a1 is actually more constrained that this
                                    uncertain = 1;
                            }
                            else {
                                uncertain = 1;
                            }
                            if (obvious_subtype(a1, a2, y0, subtype)) {
                                if (!*subtype)
                                    return 1;
                                if (jl_has_free_typevars(a2)) // a2 is actually more constrained that this
                                    uncertain = 1;
                            }
                            else {
                                uncertain = 1;
                            }
                        }
                    }
                    if (obvious_subtype(a, b, y0, subtype)) {
                        if (!*subtype)
                            return 1;
                        if (jl_has_free_typevars(b)) // b is actually more constrained that this
                            uncertain = 1;
                    }
                    else {
                        uncertain = 1;
                    }
                }
            }
            if (uncertain)
                return 0;
            *subtype = 1;
            return 1;
        }
    }
    return 0;
}

JL_DLLEXPORT int jl_obvious_subtype(jl_value_t *x, jl_value_t *y, int *subtype)
{
    return obvious_subtype(x, y, y, subtype);
}

// `env` is NULL if no typevar information is requested, or otherwise
// points to a rooted array of length `jl_subtype_env_size(y)`.
// This will be populated with the values of variables from unionall
// types at the outer level of `y`.
JL_DLLEXPORT int jl_subtype_env(jl_value_t *x, jl_value_t *y, jl_value_t **env, int envsz)
{
    jl_stenv_t e;
    if (y == (jl_value_t*)jl_any_type || x == jl_bottom_type)
        return 1;
    if (x == y ||
        (jl_typeof(x) == jl_typeof(y) &&
         (jl_is_unionall(y) || jl_is_uniontype(y)) &&
         jl_types_egal(x, y))) {
        if (envsz != 0) { // quickly copy env from x
            jl_unionall_t *ua = (jl_unionall_t*)x;
            int i;
            for (i = 0; i < envsz; i++) {
                assert(jl_is_unionall(ua));
                env[i] = (jl_value_t*)ua->var;
                ua = (jl_unionall_t*)ua->body;
            }
        }
        return 1;
    }
    int obvious_subtype = 2;
    if (jl_obvious_subtype(x, y, &obvious_subtype)) {
#ifdef NDEBUG
        if (obvious_subtype == 0)
            return obvious_subtype;
        else if (envsz == 0)
            return obvious_subtype;
#endif
    }
    else {
        obvious_subtype = 3;
    }
    init_stenv(&e, env, envsz);
    int subtype = forall_exists_subtype(x, y, &e, 0);
    free_stenv(&e);
    assert(obvious_subtype == 3 || obvious_subtype == subtype || jl_has_free_typevars(x) || jl_has_free_typevars(y));
#ifndef NDEBUG
    if (obvious_subtype == 0 || (obvious_subtype == 1 && envsz == 0))
        subtype = obvious_subtype; // this ensures that running in a debugger doesn't change the result
#endif
    if (env) {
        jl_unionall_t *ub = (jl_unionall_t*)y;
        int i;
        for (i = 0; i < envsz; i++) {
            assert(jl_is_unionall(ub));
            jl_tvar_t *var = ub->var;
            env[i] = fix_inferred_var_bound(var, env[i]);
            ub = (jl_unionall_t*)ub->body;
        }
    }
    return subtype;
}

static int subtype_in_env(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    jl_stenv_t e2;
    init_stenv(&e2, NULL, 0);
    e2.vars = e->vars;
    e2.intersection = e->intersection;
    e2.ignore_free = e->ignore_free;
    e2.invdepth = e->invdepth;
    e2.envsz = e->envsz;
    e2.envout = e->envout;
    e2.envidx = e->envidx;
    e2.Loffset = e->Loffset;
    e2.noentry = e->noentry;
    e2.noentry_depth = e->noentry_depth;
    e2.entryinst = e->entryinst;
    return forall_exists_subtype(x, y, &e2, 0);
}

// x <: y with no membership consulted (compiler §4.5): the half of an equality inside an invariant
// parameter, asked at the top level
static int subtype_noentry(jl_value_t *x, jl_value_t *y)
{
    if (x == y || y == (jl_value_t*)jl_any_type || x == jl_bottom_type)
        return 1;
    jl_stenv_t e;
    init_stenv(&e, NULL, 0);
    e.noentry = 1;
    int sub = forall_exists_subtype(x, y, &e, 0);
    free_stenv(&e);
    return sub;
}

JL_DLLEXPORT int jl_subtype(jl_value_t *x, jl_value_t *y)
{
    return jl_subtype_env(x, y, NULL, 0);
}

static int types_equal(jl_value_t *a, jl_value_t *b, int declared)
{
    if (a == b)
        return 1;
    if (jl_typeof(a) == jl_typeof(b) && jl_types_egal(a, b))
        return 1;
    if (obviously_unequal(a, b))
        return 0;
    // the following is an interleaved version of:
    //   return jl_subtype(a, b) && jl_subtype(b, a)
    // where we try to do the fast checks before the expensive ones
    if (jl_is_datatype(a) && !jl_is_concrete_type(b)) {
        // if one type looks simpler, check it on the right
        // first in order to reject more quickly.
        jl_value_t *temp = a;
        a = b;
        b = temp;
    }
    // first check if a <: b has an obvious answer
    int subtype_ab = 2;
    if (b == (jl_value_t*)jl_any_type || a == jl_bottom_type) {
        subtype_ab = 1;
    }
    else if (jl_obvious_subtype(a, b, &subtype_ab)) {
#ifdef NDEBUG
        if (subtype_ab == 0)
            return 0;
#endif
    }
    else {
        subtype_ab = 3;
    }
    // next check if b <: a has an obvious answer
    int subtype_ba = 2;
    if (a == (jl_value_t*)jl_any_type || b == jl_bottom_type) {
        subtype_ba = 1;
    }
    else if (jl_obvious_subtype(b, a, &subtype_ba)) {
#ifdef NDEBUG
        if (subtype_ba == 0)
            return 0;
#endif
    }
    else {
        subtype_ba = 3;
    }
    // finally, do full subtyping for any inconclusive test
    jl_stenv_t e;
#ifdef NDEBUG
    if (subtype_ab != 1)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(a, b, &e, 0);
        free_stenv(&e);
        assert(subtype_ab == 3 || subtype_ab == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ab != 0 && subtype_ab != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ab = subtype;
#ifdef NDEBUG
        if (subtype_ab == 0)
            return 0;
#endif
    }
#ifdef NDEBUG
    if (subtype_ba != 1)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(b, a, &e, 0);
        free_stenv(&e);
        assert(subtype_ba == 3 || subtype_ba == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ba != 0 && subtype_ba != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ba = subtype;
    }
    // all tests successful
    if (!subtype_ab || !subtype_ba)
        return 0;
    // (memberships only add equalities: types without a set, and a "no", pay nothing for the rule)
    if (!declared || (!jl_has_open_set_in(a) && !jl_has_open_set_in(b)))
        return 1;
    return jl_subtype_declared(a, b) && jl_subtype_declared(b, a);
}

// Whether two types are the same one: inside an invariant parameter, in the type cache, where a type is made, and wherever the
// runtime or the compiler asks it. By the declared types alone (compiler §4.5, §4.9): a membership absorbs nothing, and the
// could-join mode, where every two sets are each under the other, is no question about identity. `Tuple{Union{X, Y}}` is not
// `Tuple{X}`, whoever is in the sets.
JL_DLLEXPORT int jl_types_equal(jl_value_t *a, jl_value_t *b)
{
    return types_equal(a, b, 1);
}

// Julia's `==` of types, and no other caller: each a subtype of the other, by the memberships of the world it is asked in.
JL_DLLEXPORT int jl_types_equal_now(jl_value_t *a, jl_value_t *b)
{
    return types_equal(a, b, 0);
}

JL_DLLEXPORT int jl_is_not_broken_subtype(jl_value_t *a, jl_value_t *b)
{
    // TODO: the final commented out check here isn't correct; it should be closer to the
    // `issingletype` check used by `isnotbrokensubtype` in `base/compiler/typeutils.jl`
    return !jl_is_kind(b) || !jl_is_type_type(a); // || jl_is_datatype_singleton((jl_datatype_t*)jl_tparam0(a));
}

int jl_tuple1_isa(jl_value_t *child1, jl_value_t **child, size_t cl, jl_datatype_t *pdt)
{
    if (jl_is_tuple_type(pdt) && !jl_is_va_tuple(pdt)) {
        if (cl != jl_nparams(pdt))
            return 0;
        size_t i;
        if (!jl_isa(child1, jl_tparam(pdt, 0)))
            return 0;
        for (i = 1; i < cl; i++) {
            if (!jl_isa(child[i - 1], jl_tparam(pdt, i)))
                return 0;
        }
        return 1;
    }
    jl_value_t *tu = (jl_value_t*)arg_type_tuple(child1, child, cl);
    int ans;
    JL_GC_PUSH1(&tu);
    ans = jl_subtype(tu, (jl_value_t*)pdt);
    JL_GC_POP();
    return ans;
}

int jl_tuple_isa(jl_value_t **child, size_t cl, jl_datatype_t *pdt)
{
    if (cl == 0) {
        if (pdt == jl_emptytuple_type)
            return 1;
        if (jl_is_tuple_type(pdt) && (jl_nparams(pdt) != 1 || !jl_is_va_tuple(pdt)))
            return 0;
        return jl_isa(jl_emptytuple, (jl_value_t*)pdt);
    }
    return jl_tuple1_isa(child[0], &child[1], cl, pdt);
}

// returns true if the intersection of `t` and `Type` is non-empty and not a kind
// this is sufficient to determine if `isa(x, T)` can instead simply check for `typeof(x) <: T`
int jl_has_intersect_type_not_kind(jl_value_t *t)
{
    t = jl_unwrap_unionall(t);
    if (t == (jl_value_t*)jl_any_type)
        return 1;
    assert(!jl_is_vararg(t));
    if (jl_is_uniontype(t))
        return jl_has_intersect_type_not_kind(((jl_uniontype_t*)t)->a) ||
               jl_has_intersect_type_not_kind(((jl_uniontype_t*)t)->b);
    if (jl_is_typevar(t))
        return jl_has_intersect_type_not_kind(((jl_tvar_t*)t)->ub);
    if (jl_is_datatype(t)) {
        if (((jl_datatype_t*)t)->name == jl_type_typename)
            return 1;
        // a type value is a member of a set by an entry for Type{S}, and so of an intersection that names a set
        if (((jl_datatype_t*)t)->name->open_set || jl_is_all_type(t))
            return 1;
    }
    return 0;
}

// compute if DataType<:t || Union<:t || UnionAll<:t etc.
int jl_has_intersect_kind_not_type(jl_value_t *t)
{
    t = jl_unwrap_unionall(t);
    if (t == (jl_value_t*)jl_any_type || jl_is_kind(t))
        return 1;
    assert(!jl_is_vararg(t));
    if (jl_is_uniontype(t))
        return jl_has_intersect_kind_not_type(((jl_uniontype_t*)t)->a) ||
               jl_has_intersect_kind_not_type(((jl_uniontype_t*)t)->b);
    if (jl_is_typevar(t))
        return jl_has_intersect_kind_not_type(((jl_tvar_t*)t)->ub);
    return 0;
}


JL_DLLEXPORT int jl_isa(jl_value_t *x, jl_value_t *t)
{
    if (t == (jl_value_t*)jl_any_type || jl_typetagis(x,t))
        return 1;
    if (jl_typetagof(x) < (jl_max_tags << 4) && jl_is_datatype(t) && jl_typetagis(x,((jl_datatype_t*)t)->smalltag << 4))
        return 1;
    if (jl_is_type(x)) {
        if (t == (jl_value_t*)jl_type_type)
            return 1;
        if (!jl_has_free_typevars(x)) {
            if (jl_is_concrete_type(t))
                return 0;
            if (jl_is_type_type(t))
                return jl_types_equal(x, jl_tparam0(t));   // (`Type`'s parameter is invariant; compiler §4.5)
            jl_value_t *t2 = jl_unwrap_unionall(t);
            if (jl_is_datatype(t2)) {
                if (((jl_datatype_t*)t2)->name == jl_type_typename) {
                    jl_value_t *tp = jl_tparam0(t2);
                    if (jl_is_typevar(tp)) {
                        if (((jl_tvar_t*)tp)->lb == jl_bottom_type) {
                            while (jl_is_typevar(tp))
                                tp = ((jl_tvar_t*)tp)->ub;
                            if (!jl_has_free_typevars(tp))
                                return jl_subtype(x, tp);
                        }
                        else if (((jl_tvar_t*)tp)->ub == (jl_value_t*)jl_any_type) {
                            while (jl_is_typevar(tp))
                                tp = ((jl_tvar_t*)tp)->lb;
                            if (!jl_has_free_typevars(tp))
                                return jl_subtype(tp, x);
                        }
                    }
                }
                else if (!((jl_datatype_t*)t2)->name->open_set && !jl_is_all_type(t2)) {
                    return 0;
                }
                // a set, or an intersection of sets: a type value is a member by an entry for Type{S}, below
            }
            if (jl_subtype(jl_typeof(x), t))
                return 1;
            if (jl_has_intersect_type_not_kind(t2)) {
                JL_GC_PUSH1(&x);
                x = (jl_value_t*)jl_wrap_Type(x);  // TODO jb/subtype avoid jl_wrap_Type
                int ans = jl_subtype(x, t);
                JL_GC_POP();
                return ans;
            }
            return 0;
        }
    }
    if (jl_is_concrete_type(t))
        return 0;
    return jl_subtype(jl_typeof(x), t);
}

// type intersection

static jl_value_t *intersect(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param);

static jl_value_t *intersect_all(jl_value_t *x, jl_value_t *y, jl_stenv_t *e);

// intersect in nested union environment, similar to subtype_ccheck
static jl_value_t *intersect_aside(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int depth)
{
    // band-aid for #30335
    if (x == (jl_value_t*)jl_any_type && !jl_is_typevar(y))
        return y;
    if (y == (jl_value_t*)jl_any_type && !jl_is_typevar(x))
        return x;
    // band-aid for #46736 #56040
    if (obviously_in_union(x, y))
        return y;
    if (obviously_in_union(y, x))
        return x;

    jl_varbinding_t *vars = NULL;
    jl_varbinding_t *bbprev = NULL;
    jl_varbinding_t *xb = jl_is_typevar(x) ? lookup(e, (jl_tvar_t *)x) : NULL;
    jl_varbinding_t *yb = jl_is_typevar(y) ? lookup(e, (jl_tvar_t *)y) : NULL;
    int simple_x = !jl_has_free_typevars(!jl_is_typevar(x) ? x : xb ? xb->ub : ((jl_tvar_t *)x)->ub);
    int simple_y = !jl_has_free_typevars(!jl_is_typevar(y) ? y : yb ? yb->ub : ((jl_tvar_t *)y)->ub);
    if (simple_x && simple_y && !(xb && yb)) {
        vars = e->vars;
        e->vars = xb ? xb : yb;
        if (e->vars != NULL) {
            bbprev = e->vars->prev;
            e->vars->prev = NULL;
        }
    }
    jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
    int savedepth = e->invdepth;
    e->invdepth = depth;
    // a bound's meet is a subtype question: memberships count (compiler §4.5), but for a variable bound inside
    // an invariant parameter's equality
    int noentry = e->noentry;
    if (!(noentry && depth >= e->noentry_depth))
        e->noentry = 0;
    jl_value_t *res = intersect_all(x, y, e);
    e->noentry = noentry;
    e->invdepth = savedepth;
    pop_unionstate(&e->Runions, &oldRunions);
    if (bbprev) e->vars->prev = bbprev;
    if (vars) e->vars = vars;
    return res;
}

static jl_value_t *intersect_union(jl_value_t *x, jl_uniontype_t *u, jl_stenv_t *e, int8_t R, int param)
{
    int no_free = !jl_has_free_typevars(x) && !jl_has_free_typevars((jl_value_t*)u);
    if (param == 2 || no_free) {
        jl_value_t *a=NULL, *b=NULL;
        JL_GC_PUSH2(&a, &b);
        jl_varbinding_t *vars = NULL;
        if (no_free) {
            vars = e->vars;
            e->vars = NULL;
        }
        jl_saved_unionstate_t oldRunions; push_unionstate(&oldRunions, &e->Runions);
        a = R ? intersect_all(x, u->a, e) : intersect_all(u->a, x, e);
        b = R ? intersect_all(x, u->b, e) : intersect_all(u->b, x, e);
        pop_unionstate(&e->Runions, &oldRunions);
        if (vars) e->vars = vars;
        jl_value_t *i = simple_join(a,b);
        JL_GC_POP();
        return i;
    }
    jl_value_t *choice = pick_union_element((jl_value_t*)u, e, 1);
    // try all possible choices in covariant position; union them all together at the top level
    return R ? intersect(x, choice, e, param) : intersect(choice, x, e, param);
}

// set a variable to a non-type constant
static jl_value_t *set_var_to_const(jl_varbinding_t *bb, jl_value_t *v JL_MAYBE_UNROOTED, jl_stenv_t *e, int R)
{
    int offset = R ? -e->Loffset : e->Loffset;
    if (bb->lb == jl_bottom_type && bb->ub == (jl_value_t*)jl_any_type) {
        if (offset == 0)
            bb->lb = bb->ub = v;
        else if (jl_is_long(v)) {
            size_t iv = jl_unbox_long(v);
            v = jl_box_long(iv + offset);
            bb->lb = bb->ub = v;
            // Here we always return the shorter `Vararg`'s length.
            if (offset > 0)
                return jl_box_long(iv);
        }
        else
            return jl_bottom_type;
    }
    else if (jl_is_long(v) && jl_is_long(bb->lb)) {
        if (jl_unbox_long(v) + offset != jl_unbox_long(bb->lb))
            return jl_bottom_type;
        // Here we always return the shorter `Vararg`'s length.
        if (offset < 0) return bb->lb;
    }
    else if (!jl_egal(v, bb->lb)) {
        return jl_bottom_type;
    }
    return v;
}

static jl_value_t *bound_var_below(jl_tvar_t *tv, jl_varbinding_t *bb, jl_stenv_t *e, int R) {
    if (!bb)
        return (jl_value_t*)tv;
    if (bb->depth0 != e->invdepth)
        return jl_bottom_type;
    e->invdepth++;
    record_var_occurrence(bb, e, 2);
    e->invdepth--;
    int offset = R ? -e->Loffset : e->Loffset;
    if (jl_is_long(bb->lb)) {
        ssize_t blb = jl_unbox_long(bb->lb);
        if (blb < offset || blb < 0)
            return jl_bottom_type;
        // Here we always return the shorter `Vararg`'s length.
        if (offset <= 0)
            return bb->lb;
        return jl_box_long(blb - offset);
    }
    if (offset > 0) {
        if (bb->innervars == NULL)
            bb->innervars = jl_alloc_array_1d(jl_array_any_type, 0);
        jl_value_t *ntv = NULL;
        JL_GC_PUSH1(&ntv);
        ntv = (jl_value_t *)jl_new_typevar(tv->name, jl_bottom_type, (jl_value_t *)jl_any_type);
        jl_array_ptr_1d_push(bb->innervars, ntv);
        JL_GC_POP();
        return ntv;
    }
    return (jl_value_t*)tv;
}

static int subtype_by_bounds(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_NOTSAFEPOINT;

// similar to `subtype_by_bounds`, used to avoid stack-overflow caused by circular constraints.
static int try_subtype_by_bounds(jl_value_t *a, jl_value_t *b, jl_stenv_t *e)
{
    if (jl_is_uniontype(a))
        return try_subtype_by_bounds(((jl_uniontype_t *)a)->a, b, e) &&
               try_subtype_by_bounds(((jl_uniontype_t *)a)->b, b, e);
    else if (jl_is_uniontype(b))
        return try_subtype_by_bounds(a, ((jl_uniontype_t *)b)->a, e) ||
               try_subtype_by_bounds(a, ((jl_uniontype_t *)b)->b, e);
    else if (a == jl_bottom_type || b == (jl_value_t *)jl_any_type || obviously_egal(a, b))
        return 1;
    else if (!jl_is_typevar(b))
        return 0;
    else if (jl_is_typevar(a) && subtype_by_bounds(a, b, e))
        return 1;
    // check if `Union{a, ...} <: b`.
    jl_varbinding_t *vb = lookup(e, (jl_tvar_t *)b);
    jl_value_t *blb = vb ? vb->lb : ((jl_tvar_t *)b)->lb;
    return obviously_in_union(a, blb);
}

static int try_subtype_in_env(jl_value_t *a, jl_value_t *b, jl_stenv_t *e)
{
    if (try_subtype_by_bounds(a, b, e))
        return 1;
    jl_savedenv_t se;
    save_env(e, &se, 1);
    int ret = subtype_in_env(a, b, e);
    restore_env(e, &se, 1);
    free_env(&se);
    return ret;
}

static void set_bound(jl_value_t **bound, jl_value_t *val, jl_tvar_t *v, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (in_union(val, (jl_value_t*)v))
        return;
    jl_varbinding_t *btemp = e->vars;
    while (btemp != NULL) {
        if ((btemp->lb == (jl_value_t*)v || btemp->ub == (jl_value_t*)v) &&
            in_union(val, (jl_value_t*)btemp->var))
            return;
        btemp = btemp->prev;
    }
    *bound = val;
}

// subtype, treating all vars as existential
static int subtype_in_env_existential(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    if (x == jl_bottom_type || y == (jl_value_t*)jl_any_type || obviously_in_union(y, x))
        return 1;
    int8_t *rs = (int8_t*)alloca(current_env_length(e));
    jl_varbinding_t *v = e->vars;
    int n = 0;
    while (v != NULL) {
        rs[n++] = v->existential;
        v->existential = 1;
        v = v->prev;
    }
    int issub = subtype_in_env(x, y, e);
    n = 0; v = e->vars;
    while (v != NULL) {
        v->existential = rs[n++];
        v = v->prev;
    }
    return issub;
}

// See if var y is reachable from x via bounds; used to avoid cycles.
static int _reachable_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e, jl_typeenv_t *log)
{
    if (in_union(x, (jl_value_t*)y))
        return 1;
    if (jl_is_uniontype(x))
        return _reachable_var(((jl_uniontype_t *)x)->a, y, e, log) ||
               _reachable_var(((jl_uniontype_t *)x)->b, y, e, log);
    if (!jl_is_typevar(x))
        return 0;
    jl_typeenv_t *t = log;
    while (t != NULL) {
        if (x == (jl_value_t *)t->var)
            return 0;
        t = t->prev;
    }
    jl_varbinding_t *xv = lookup(e, (jl_tvar_t*)x);
    jl_value_t *lb = xv == NULL ? ((jl_tvar_t*)x)->lb : xv->lb;
    jl_value_t *ub = xv == NULL ? ((jl_tvar_t*)x)->ub : xv->ub;
    jl_typeenv_t newlog = { (jl_tvar_t*)x, NULL, log };
    return _reachable_var(ub, y, e, &newlog) || _reachable_var(lb, y, e, &newlog);
}

static int reachable_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e)
{
    return _reachable_var(x, y, e, NULL);
}

// check whether setting v == t implies v == SomeType{v}, which is unsatisfiable.
static int check_unsat_bound(jl_value_t *t, jl_tvar_t *v, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (var_occurs_inside(t, v, 0, 0))
        return 1;
    jl_varbinding_t *btemp = e->vars;
    while (btemp != NULL) {
        if (btemp->lb == (jl_value_t*)v && btemp->ub == (jl_value_t*)v &&
            var_occurs_inside(t, btemp->var, 0, 0))
            return 1;
        btemp = btemp->prev;
    }
    return 0;
}


static int intersect_var_ccheck_in_env(jl_value_t *xlb, jl_value_t *xub, jl_value_t *ylb, jl_value_t *yub, jl_stenv_t *e, int flip);

// `a` is the parameter `i` of `t`: whether the bounds of the variable it meets are given by `t` (meets_by_making)
static int intersect_given_ccheck(jl_varbinding_t *bb, jl_value_t *a, jl_datatype_t *t, size_t i, jl_stenv_t *e, int flip)
{
    jl_value_t *ub = NULL, *lb = NULL;
    JL_GC_PUSH2(&ub, &lb);
    ub = made_bound(t, i, 1);
    lb = made_bound(t, i, 0);
    int ans = 0;
    if (ub != NULL || lb != NULL) {
        jl_declared_t last = declared_begin();
        ans = intersect_var_ccheck_in_env(bb->lb, bb->ub, ub != NULL ? ub : a, lb != NULL ? lb : a, e, flip);
        declared_end(last);
    }
    JL_GC_POP();
    return ans;
}

static jl_value_t *intersect_var_(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int8_t R, int param);

// a variable meets a type: its bounds are subtype questions, so memberships count there, also
// inside an invariant parameter (compiler §4.5)
static jl_value_t *intersect_var(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int8_t R, int param)
{
    int noentry = e->noentry;
    jl_varbinding_t *bb = noentry ? lookup(e, b) : NULL;
    if (!(noentry && bb != NULL && bb->depth0 >= e->noentry_depth))
        e->noentry = 0;
    jl_value_t *res = intersect_var_(b, a, e, R, param);
    e->noentry = noentry;
    return res;
}

static jl_value_t *intersect_var_(jl_tvar_t *b, jl_value_t *a, jl_stenv_t *e, int8_t R, int param)
{
    jl_varbinding_t *bb = lookup(e, b);
    if (bb == NULL)
        return R ? intersect_aside(a, b->ub, e, 0) : intersect_aside(b->ub, a, e, 0);
    if (reachable_var(bb->lb, b, e) || reachable_var(bb->ub, b, e))
        return a;
    if (bb->lb == bb->ub && jl_is_typevar(bb->lb))
        return R ? intersect(a, bb->lb, e, param) : intersect(bb->lb, a, e, param);
    jl_datatype_t *made = e->made; // (for this variable: a question on the way is about another)
    e->made = NULL;
    if (!jl_is_type(a) && !jl_is_typevar(a))
        return set_var_to_const(bb, a, e, R);
    if (param == 2) {
        jl_value_t *ub = NULL;
        JL_GC_PUSH1(&ub);
        if (!jl_has_free_typevars(a)) {
            if (R) flip_offset(e);
            int ccheck = intersect_var_ccheck_in_env(bb->lb, bb->ub, a, a, e, !R);
            if (!ccheck && made != NULL)
                ccheck = intersect_given_ccheck(bb, a, made, e->made_at, e, !R);
            if (R) flip_offset(e);
            if (!ccheck) {
                JL_GC_POP();
                return jl_bottom_type;
            }
            ub = a;
        }
        else {
            e->triangular++;
            ub = R ? intersect_aside(a, bb->ub, e, bb->depth0) : intersect_aside(bb->ub, a, e, bb->depth0);
            e->triangular--;
            jl_savedenv_t se;
            save_env(e, &se, 1);
            int issub = subtype_in_env_existential(bb->lb, ub, e);
            restore_env(e, &se, 1);
            free_env(&se);
            if (!issub) {
                JL_GC_POP();
                return jl_bottom_type;
            }
        }
        if (ub != (jl_value_t*)b) {
            if (jl_has_free_typevars(ub)) {
                if (check_unsat_bound(ub, b, e)) {
                    JL_GC_POP();
                    return jl_bottom_type;
                }
            }
            bb->ub = ub;
            if ((jl_is_uniontype(ub) && !jl_is_uniontype(a)) ||
                (jl_is_unionall(ub) && !jl_is_unionall(a)))
                ub = (jl_value_t*)b;
            else
                bb->lb = ub;
        }
        JL_GC_POP();
        return ub;
    }
    jl_value_t *ub = R ? intersect_aside(a, bb->ub, e, bb->depth0) : intersect_aside(bb->ub, a, e, bb->depth0);
    if (ub == jl_bottom_type)
        return jl_bottom_type;
    if (bb->constraintkind == 1 || (e->triangular && param == 1)) {
        if (e->triangular && check_unsat_bound(ub, b, e))
            return jl_bottom_type;
        set_bound(&bb->ub, ub, b, e);
        return (jl_value_t*)b;
    }
    else if (bb->constraintkind == 0) {
        JL_GC_PUSH1(&ub);
        if (!jl_is_typevar(a) && try_subtype_in_env(bb->ub, a, e)) {
            JL_GC_POP();
            return (jl_value_t*)b;
        }
        JL_GC_POP();
        return ub;
    }
    assert(bb->constraintkind == 2);
    if (ub == a && bb->lb != jl_bottom_type)
        return ub;
    if (jl_egal(bb->ub, bb->lb))
        return ub;
    if (is_leaf_bound(ub))
        set_bound(&bb->lb, ub, b, e);
    // TODO: can we improve this bound by pushing a new variable into the environment
    // and adding that to the lower bound of our variable?
    //jl_value_t *ntv = NULL;
    //JL_GC_PUSH2(&ntv, &ub);
    //if (bb->innervars == NULL)
    //    bb->innervars = jl_alloc_array_1d(jl_array_any_type, 0);
    //ntv = (jl_value_t*)jl_new_typevar(b->name, bb->lb, ub);
    //jl_array_ptr_1d_push(bb->innervars, ntv);
    //jl_value_t *lb = simple_join(b->lb, ntv);
    //JL_GC_POP();
    //bb->lb = lb;
    return ub;
}

// test whether `var` occurs inside constructors. `want_inv` tests only inside
// invariant constructors. `inside` means we are currently inside a constructor of the
// requested kind.
static int var_occurs_inside(jl_value_t *v, jl_tvar_t *var, int inside, int want_inv) JL_NOTSAFEPOINT
{
    if (v == (jl_value_t*)var) {
        return inside;
    }
    else if (jl_is_uniontype(v)) {
        return var_occurs_inside(((jl_uniontype_t*)v)->a, var, inside, want_inv) ||
            var_occurs_inside(((jl_uniontype_t*)v)->b, var, inside, want_inv);
    }
    else if (jl_is_unionall(v)) {
        jl_unionall_t *ua = (jl_unionall_t*)v;
        if (ua->var == var)
            return 0;
        if (var_occurs_inside(ua->var->lb, var, inside, want_inv) || var_occurs_inside(ua->var->ub, var, inside, want_inv))
            return 1;
        return var_occurs_inside(ua->body, var, inside, want_inv);
    }
    else if (jl_is_vararg(v)) {
        jl_vararg_t *vm = (jl_vararg_t*)v;
        if (vm->T) {
            if (var_occurs_inside(vm->T, var, inside || !want_inv, want_inv))
                return 1;
            return vm->N && var_occurs_inside(vm->N, var, 1, want_inv);
        }
    }
    else if (jl_is_datatype(v)) {
        size_t i;
        if (jl_is_all_type(v) && jl_is_tuple_type(jl_tparam0(v)))
            // an intersection's components are covariant positions, as a tuple's (compiler §4.9)
            return var_occurs_inside(jl_tparam0(v), var, inside, want_inv);
        int istuple = jl_is_tuple_type(v);
        for (i=0; i < jl_nparams(v); i++) {
            int ins_i = inside || !want_inv || !istuple;
            if (var_occurs_inside(jl_tparam(v,i), var, ins_i, want_inv))
                return 1;
        }
    }
    return 0;
}

// Substitute a variable's value in a meet. The meet rests on no membership a bound of a type in it would ask (compiler
// §4.8): `Tuple{Type{T},Foo{T}} where T` meets `Tuple{Type{S},Any}` at `Foo{S}` whether or not `S` is in the bound's set
// now, and whether or not `Foo{S}` exists already. A method lookup keeps no edge to a method whose meet is empty.
static jl_value_t *meet_substitute(jl_value_t *t, jl_tvar_t *var, jl_value_t *val, int nothrow)
{
    int last = jl_set_making_fields(1);
    jl_value_t *res = jl_substitute_var_nothrow(t, var, val, nothrow);
    jl_set_making_fields(last);
    return res;
}

static jl_value_t *omit_bad_union(jl_value_t *u, jl_tvar_t *t)
{
    if (!jl_has_typevar(u, t))
        return u; // return u if possible as many checks use `==`.
    jl_value_t *res = NULL;
    if (jl_is_unionall(u)) {
        jl_tvar_t *var = ((jl_unionall_t *)u)->var;
        jl_value_t *ub = var->ub, *body = ((jl_unionall_t *)u)->body;
        assert(var != t);
        JL_GC_PUSH3(&ub, &body, &var);
        body = omit_bad_union(body, t);
        if (!jl_has_typevar(body, var)) {
            res = body;
        }
        else if (jl_has_typevar(var->lb, t)) {
            res = jl_bottom_type;
        }
        else {
            ub = omit_bad_union(ub, t);
            if (ub == jl_bottom_type && var->lb != ub) {
                res = jl_bottom_type;
            }
            else if (obviously_egal(var->lb, ub)) {
                res = meet_substitute(body, var, ub, 2);
                if (res == NULL)
                    res = jl_bottom_type;
            }
            else {
                if (ub != var->ub) {
                    var = jl_new_typevar(var->name, var->lb, ub);
                    body = jl_substitute_var(body, ((jl_unionall_t *)u)->var, (jl_value_t *)var);
                }
                res = jl_new_struct(jl_unionall_type, var, body);
            }
        }
        JL_GC_POP();
    }
    else if (jl_is_uniontype(u)) {
        jl_value_t *a = ((jl_uniontype_t *)u)->a;
        jl_value_t *b = ((jl_uniontype_t *)u)->b;
        JL_GC_PUSH2(&a, &b);
        a = omit_bad_union(a, t);
        b = omit_bad_union(b, t);
        res = simple_join(a, b);
        JL_GC_POP();
    }
    else {
        res = jl_bottom_type;
    }
    assert(res != NULL);
    return res;
}

// TODO: fuse with reachable_var?
static int has_typevar_via_flatten_env(jl_value_t *x, jl_tvar_t *t, jl_ivarbinding_t *allvars, int8_t *checked) {
    if (jl_is_unionall(x)) {
        jl_tvar_t *var = ((jl_unionall_t *)x)->var;
        if (has_typevar_via_flatten_env(var->lb, t, allvars, checked) ||
            has_typevar_via_flatten_env(var->ub, t, allvars, checked))
            return 1;
        return has_typevar_via_flatten_env(((jl_unionall_t *)x)->body, t, allvars, checked);
    }
    else if (jl_is_uniontype(x)) {
        return has_typevar_via_flatten_env(((jl_uniontype_t *)x)->a, t, allvars, checked) ||
            has_typevar_via_flatten_env(((jl_uniontype_t *)x)->b, t, allvars, checked);
    }
    else if (jl_is_vararg(x)) {
        jl_vararg_t *v = (jl_vararg_t *)x;
        return (v->T && has_typevar_via_flatten_env(v->T, t, allvars, checked)) ||
            (v->N && has_typevar_via_flatten_env(v->N, t, allvars, checked));
    }
    else if (jl_is_datatype(x)) {
        for (size_t i = 0; i < jl_nparams(x); i++) {
            if (has_typevar_via_flatten_env(jl_tparam(x, i), t, allvars, checked))
                return 1;
        }
        return 0;
    }
    else if (jl_is_typevar(x)) {
        if (t == (jl_tvar_t *)x)
            return 1;
        size_t ind = 0;
        jl_ivarbinding_t *itemp = allvars;
        while (itemp && *itemp->var != (jl_tvar_t *)x)
        {
            ind++;
            itemp = itemp->next;
        }
        if (itemp == NULL || checked[ind])
            return 0;
        checked[ind] = 1;
        return has_typevar_via_flatten_env(*itemp->lb, t, allvars, checked) ||
            has_typevar_via_flatten_env(*itemp->ub, t, allvars, checked);
    }
    return 0;
}

// Caller might not have rooted `res`
static jl_value_t *finish_unionall(jl_value_t *res JL_MAYBE_UNROOTED, jl_varbinding_t *vb, jl_unionall_t *u, jl_stenv_t *e)
{
    jl_value_t *varval = NULL, *ilb = NULL, *iub = NULL, *nivar = NULL;
    jl_tvar_t *newvar = vb->var, *ivar = NULL;
    JL_GC_PUSH6(&res, &newvar, &ivar, &nivar, &ilb, &iub);
    // try to reduce var to a single value
    if (jl_is_long(vb->ub) && jl_is_typevar(vb->lb)) {
        varval = vb->ub;
    }
    else if (obviously_egal(vb->lb, vb->ub)) {
        // given x<:T<:x, substitute x for T
        varval = vb->ub;
    }
    // TODO: `vb.occurs_cov == 1`, we could also substitute Tuple{<:X} => Tuple{X},
    // but it may change some ambiguity errors so we don't need to do it yet.
    else if (vb->occurs_cov && is_leaf_bound(vb->ub) && !jl_has_free_typevars(vb->ub)) {
        // replace T<:x with x in covariant position when possible
        varval = vb->ub;
    }

    if (vb->intvalued) {
        if ((varval && jl_is_long(varval)) ||
            (vb->lb == jl_bottom_type && vb->ub == (jl_value_t*)jl_any_type) ||
            (jl_is_typevar(vb->lb) && vb->ub == vb->lb)) {
            // int-valued typevar must either be an Int, or have Bottom-Any bounds,
            // or be set equal to another typevar.
        }
        else {
            JL_GC_POP();
            return jl_bottom_type;
        }
    }

    // TODO: this can prevent us from matching typevar identities later
    if (!varval && (vb->lb != vb->var->lb || vb->ub != vb->var->ub))
        newvar = jl_new_typevar(vb->var->name, vb->lb, vb->ub);

    // flatten all innervar into a (reversed) list
    size_t icount = 0;
    if (vb->innervars)
        icount += jl_array_nrows(vb->innervars);
    for (jl_varbinding_t *btemp = e->vars; btemp != NULL; btemp = btemp->prev) {
        if (btemp->innervars != NULL)
            icount += jl_array_nrows(btemp->innervars);
    }
    jl_svec_t *p = NULL;
    jl_value_t **iparams;
    jl_value_t **roots;
    JL_GC_PUSHARGS(roots, icount < 22 ? 3*icount : 1);
    if (icount < 22) {
        iparams = roots;
    }
    else {
        p = jl_alloc_svec(3*icount);
        roots[0] = (jl_value_t*)p;
        iparams = jl_svec_data(p);
    }
    jl_ivarbinding_t *allvars = NULL;
    size_t niparams = 0;
    if (vb->innervars) {
        for (size_t i = 0; i < jl_array_nrows(vb->innervars); i++) {
            jl_tvar_t *ivar = (jl_tvar_t *)jl_array_ptr_ref(vb->innervars, i);
            jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
            inew->var = (jl_tvar_t **)&iparams[niparams++]; *inew->var = ivar;
            inew->lb = &iparams[niparams++]; *inew->lb = ivar->lb;
            inew->ub = &iparams[niparams++]; *inew->ub = ivar->ub;
            inew->root = vb;
            inew->next = allvars;
            allvars = inew;
        }
    }
    for (jl_varbinding_t *btemp = e->vars; btemp != NULL; btemp = btemp->prev) {
        jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
        inew->var = &btemp->var;
        inew->lb = &btemp->lb;
        inew->ub = &btemp->ub;
        inew->root = btemp;
        inew->next = allvars;
        allvars = inew;
        if (btemp->innervars) {
            for (size_t i = 0; i < jl_array_nrows(btemp->innervars); i++) {
                jl_tvar_t *ivar = (jl_tvar_t *)jl_array_ptr_ref(btemp->innervars, i);
                jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
                inew->var = (jl_tvar_t **)&iparams[niparams++]; *inew->var = ivar;
                inew->lb = &iparams[niparams++]; *inew->lb = ivar->lb;
                inew->ub = &iparams[niparams++]; *inew->ub = ivar->ub;
                inew->root = btemp;
                inew->next = allvars;
                allvars = inew;
            }
        }
    }

    // remove/replace/rewrap free occurrences of this var in the environment
    int wrapped = 0;
    jl_ivarbinding_t *pwrap = NULL;
    int vcount = icount + current_env_length(e);
    int8_t *checked = (int8_t *)alloca(vcount);
    for (jl_ivarbinding_t *btemp = allvars, *pbtemp = NULL; btemp != NULL; btemp = btemp->next) {
        int bdepth0 = btemp->root->depth0;
        int innerflag = 0;
        ivar = *btemp->var;
        ilb = *btemp->lb;
        iub = *btemp->ub;
        if (jl_has_typevar(ilb, vb->var)) {
            assert(btemp->root->var == ivar || bdepth0 == vb->depth0);
            if (vb->lb == (jl_value_t*)ivar) {
                JL_GC_POP();
                JL_GC_POP();
                return jl_bottom_type;
            }
            if (varval) {
                JL_TRY {
                    *btemp->lb = meet_substitute(ilb, vb->var, varval, 0);
                }
                JL_CATCH {
                    res = jl_bottom_type;
                }
            }
            else if (ilb == (jl_value_t*)vb->var) {
                *btemp->lb = vb->lb;
            }
            else {
                innerflag |= 1;
            }
        }
        if (jl_has_typevar(iub, vb->var)) {
            assert(btemp->root->var == ivar || bdepth0 == vb->depth0);
            if (vb->ub == (jl_value_t*)ivar) {
                *btemp->ub = omit_bad_union(iub, vb->var);
                if (*btemp->ub == jl_bottom_type && *btemp->ub != *btemp->lb) {
                    JL_GC_POP();
                    JL_GC_POP();
                    return jl_bottom_type;
                }
            }
            if (varval) {
                iub = meet_substitute(iub, vb->var, varval, 2);
                if (iub == NULL)
                    res = jl_bottom_type;
                else
                    *btemp->ub = iub;
            }
            else if (iub == (jl_value_t*)vb->var) {
                // TODO: this loses some constraints, such as in this test, where we replace T4<:S3 (e.g. T4==S3 since T4 only appears covariantly once) with T4<:Any
                // a = Tuple{Float64,T3,T4} where T4 where T3
                // b = Tuple{S2,Tuple{S3},S3} where S2 where S3
                // Tuple{Float64, T3, T4} where {S3, T3<:Tuple{S3}, T4<:S3}
                *btemp->ub = vb->ub;
            }
            else {
                innerflag |= 2;
            }
            if (innerflag) {
                memset(checked, 0, vcount);
                if (bdepth0 != vb->depth0 ||
                    has_typevar_via_flatten_env(vb->lb, ivar, allvars, checked) ||
                    has_typevar_via_flatten_env(vb->ub, ivar, allvars, checked)) {
                    if (innerflag & 1)
                        *btemp->lb = jl_new_struct(jl_unionall_type, vb->var, ilb);
                    if (innerflag & 2)
                        *btemp->ub = jl_new_struct(jl_unionall_type, vb->var, iub);
                }
                else {
                    assert(btemp->root != vb);
                    // if our variable is T, and some outer variable has constraint S = Ref{T},
                    // move the `where T` outside `where S` instead of putting it here. issue #21243.
                    if (newvar != vb->var) {
                        if (innerflag & 1)
                            *btemp->lb = jl_substitute_var(ilb, vb->var, (jl_value_t*)newvar);
                        if (innerflag & 2)
                            *btemp->ub = jl_substitute_var(iub, vb->var, (jl_value_t*)newvar);
                    }
                    if (!wrapped)
                        pwrap = pbtemp;
                    wrapped = 1;
                }
            }
            assert((jl_value_t*)ivar != *btemp->lb);
            assert((jl_value_t*)ivar != *btemp->ub);
        }
        pbtemp = btemp;
    }

    // Insert the newvar into the (reversed) var list if needed.
    if (wrapped) {
        jl_ivarbinding_t *wrap = pwrap == NULL ? allvars : pwrap->next;
        jl_ivarbinding_t *inew = (jl_ivarbinding_t *)alloca(sizeof(jl_ivarbinding_t));
        inew->var = &newvar;
        inew->lb = &newvar->lb;
        inew->ub = &newvar->ub;;
        inew->root = wrap->root;
        inew->next = wrap;
        if (pwrap != NULL)
            pwrap->next = inew;
        else
            allvars = inew;
        vcount++;
    }

    // Re-sort the innervar inside the (reversed) var list.
    // `jl_has_typevar` is used as the partial-ordering predicate.
    // If this is slow, we could possibly switch to a simpler graph sort, such as Tarjan's SCC.
    if (icount > 0) {
        jl_ivarbinding_t *pib1 = NULL;
#ifndef NDEBUG
        size_t sort_count = 0;
#endif
        while (1) {
            jl_ivarbinding_t *ib1 = pib1 == NULL ? allvars : pib1->next;
            if (ib1 == NULL) break;
            assert((++sort_count) <= (vcount * (vcount + 1)) >> 1);
            int lbfree = jl_has_free_typevars(*ib1->lb);
            int ubfree = jl_has_free_typevars(*ib1->ub);
            if (lbfree || ubfree) {
                int changed = 0;
                jl_ivarbinding_t *pib2 = ib1, *ib2 = ib1->next;
                while (ib2 != NULL) {
                    int isinnervar = ib2->root->var != *ib2->var;
                    if (isinnervar && ib1->root->depth0 == ib2->root->depth0 &&
                        ((lbfree && jl_has_typevar(*ib1->lb, *ib2->var)) ||
                         (ubfree && jl_has_typevar(*ib1->ub, *ib2->var)))) {
                        pib2->next = ib2->next;
                        ib2->next = ib1;
                        ib2->root = ib1->root;
                        if (pib1)
                            pib1->next = ib2;
                        else
                            allvars = ib2;
                        changed = 1;
                        break;
                    }
                    pib2 = ib2;
                    ib2 = ib2->next;
                }
                if (changed) continue;
            }
            pib1 = ib1;
        }
    }

    // Freeze the innervars' lb/ub and perform substitution if needed.
    for (jl_ivarbinding_t *btemp1 = allvars; btemp1 != NULL; btemp1 = btemp1->next) {
        ivar = *btemp1->var;
        ilb = *btemp1->lb;
        iub = *btemp1->ub;
        int isinnervar = btemp1->root->var != ivar;
        if (isinnervar && (ivar->lb != ilb || ivar->ub != iub)) {
            nivar = (jl_value_t *)jl_new_typevar(ivar->name, ilb, iub);
            if (jl_has_typevar(res, ivar))
                res = jl_substitute_var(res, ivar, nivar);
            for (jl_ivarbinding_t *btemp2 = btemp1->next; btemp2 != NULL; btemp2 = btemp2->next) {
                ilb = *btemp2->lb;
                iub = *btemp2->ub;
                if (jl_has_typevar(ilb, ivar))
                    *btemp2->lb = jl_substitute_var(ilb, ivar, nivar);
                if (jl_has_typevar(iub, ivar))
                    *btemp2->ub = jl_substitute_var(iub, ivar, nivar);
            }
            if (!wrapped && !varval) {
                // newvar also needs bounds substitution.
                if (jl_has_typevar(vb->lb, ivar))
                    vb->lb = jl_substitute_var(vb->lb, ivar, nivar);
                if (jl_has_typevar(vb->ub, ivar))
                    vb->ub = jl_substitute_var(vb->ub, ivar, nivar);
            }
            *btemp1->var = (jl_tvar_t *)nivar;
        }
    }

    // Switch back the innervars' storage.
    while (1) {
        jl_ivarbinding_t *btemp = allvars;
        jl_varbinding_t *root = btemp ? btemp->root : vb;
        size_t icount = 0;
        while (btemp && btemp->root == root) {
            btemp = btemp->next;
            icount++;
        }
        if (root != vb) icount--;
        if (root->innervars != NULL) {
            jl_array_t *rinnervars = root->innervars;
            JL_GC_PROMISE_ROOTED(rinnervars);
            size_t len = jl_array_nrows(rinnervars);
            if (icount > len)
                jl_array_grow_end(rinnervars, icount - len);
            if (icount < len)
                jl_array_del_end(rinnervars, len - icount);
        }
        else if (icount > 0) {
            root->innervars = jl_alloc_array_1d(jl_array_any_type, icount);
        }
        btemp = allvars;
        for (size_t i = icount; i > 0; i--) {
            jl_array_ptr_set(root->innervars, i - 1, (jl_value_t*)*btemp->var);
            btemp = btemp->next;
        }
        if (root == vb) break;
        assert(*btemp->var == root->var);
        allvars = btemp->next;
        assert(allvars == NULL || allvars->root != root);
    }
    JL_GC_POP();

    // if `v` still occurs, re-wrap body in `UnionAll v` or eliminate the UnionAll
    if (jl_has_typevar(res, vb->var)) {
        if (varval) {
            // you can construct `T{x} where x` even if T's parameter is actually
            // limited. in that case we might get an invalid instantiation here.
            res = meet_substitute(res, vb->var, varval, 2);
            // simplify chains of UnionAlls where bounds become equal
            while (res != NULL && jl_is_unionall(res) && obviously_egal(((jl_unionall_t*)res)->var->lb,
                                                         ((jl_unionall_t*)res)->var->ub)) {
                jl_unionall_t * ures = (jl_unionall_t *)res;
                res = meet_substitute(ures->body, ures->var, ures->var->lb, 2);
            }
            if (res == NULL)
                res = jl_bottom_type;
        }
        else {
            // re-fresh newvar if bounds changed.
            if (vb->lb != newvar->lb || vb->ub != newvar->ub)
                newvar = jl_new_typevar(newvar->name, vb->lb, vb->ub);
            if (newvar != vb->var)
                res = jl_substitute_var(res, vb->var, (jl_value_t*)newvar);
            varval = (jl_value_t*)newvar;
            if (!wrapped)
                res = jl_type_unionall((jl_tvar_t*)newvar, res);
        }
    }

    if (vb->innervars != NULL) {
        for (size_t i = 0; i < jl_array_nrows(vb->innervars); i++) {
            jl_tvar_t *var = (jl_tvar_t*)jl_array_ptr_ref(vb->innervars, i);
            res = jl_type_unionall(var, res);
        }
    }

    if (vb->existential && e->envidx < e->envsz) {
        jl_value_t *oldval = e->envout[e->envidx];
        if (!varval || (!is_leaf_bound(varval) && !vb->occurs_inv))
            e->envout[e->envidx] = (jl_value_t*)vb->var;
        else if (!(oldval && jl_is_typevar(oldval) && jl_is_long(varval)))
            e->envout[e->envidx] = varval;
    }

    JL_GC_POP();
    return res;
}

static jl_value_t *intersect_unionall_(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e, int8_t R, int param, jl_varbinding_t *vb)
{
    jl_varbinding_t *btemp = e->vars;
    int envsize = 0;
    while (btemp != NULL) {
        envsize++;
        if (envsize > 120) {
            vb->limited = 1;
            return t;
        }
        btemp = btemp->prev;
    }
    u = unalias_unionall(u, e);
    JL_GC_PUSH1(&u);
    vb->var = u->var;
    e->vars = vb;
    jl_value_t *res;
    if (R) {
        e->envidx++;
        res = intersect(t, u->body, e, param);
        e->envidx--;
    }
    else {
        res = intersect(u->body, t, e, param);
    }
    vb->concrete |= (vb->occurs_cov > 1 && is_leaf_typevar(u->var) &&
                     !var_occurs_invariant(u->body, u->var));

    // handle the "diagonal dispatch" rule, which says that a type var occurring more
    // than once, and only in covariant position, is constrained to concrete types. E.g.
    //  ( Tuple{Int, Int}    <: Tuple{T, T} where T) but
    // !( Tuple{Int, String} <: Tuple{T, T} where T)
    // Then check concreteness by checking that the lower bound is not an abstract type.
    if (res != jl_bottom_type && vb->concrete) {
        if (jl_is_typevar(vb->lb)) {
        }
        else if (!is_leaf_bound(vb->lb)) {
            res = jl_bottom_type;
        }
    }

    e->vars = vb->prev;

    if (res != jl_bottom_type) {
        if (vb->ub == jl_bottom_type && vb->occurs_cov) {
            // T=Bottom in covariant position
            res = jl_bottom_type;
        }
        else if (jl_has_typevar(vb->lb, u->var)) {
            // fail on circular constraints
            res = jl_bottom_type;
        }
        else {
            JL_GC_PUSH1(&res);
            vb->ub = omit_bad_union(vb->ub, u->var);
            JL_GC_POP();
            if (vb->ub == jl_bottom_type && vb->ub != vb->lb)
                res = jl_bottom_type;
        }
    }
    if (res != jl_bottom_type)
        // res is rooted by callee
        res = finish_unionall(res, vb, u, e);
    JL_GC_POP();
    return res;
}

static int always_occurs_cov(jl_value_t *v, jl_tvar_t *var, int param) JL_NOTSAFEPOINT
{
    if (param > 1) {
        return 0;
    }
    else if (v == (jl_value_t*)var) {
        return param == 1;
    }
    else if (jl_is_uniontype(v)) {
        return always_occurs_cov(((jl_uniontype_t*)v)->a, var, param) &&
               always_occurs_cov(((jl_uniontype_t*)v)->b, var, param);
    }
    else if (jl_is_unionall(v)) {
        jl_unionall_t *ua = (jl_unionall_t*)v;
        return ua->var != var && (
            always_occurs_cov(ua->var->ub, var, 0) ||
            always_occurs_cov(ua->body, var, param));
    }
    else if (jl_is_vararg(v)) {
        jl_vararg_t *vm = (jl_vararg_t*)v;
        return vm->T && always_occurs_cov(vm->T, var, param);
    }
    else if (jl_is_datatype(v)) {
        if (jl_is_all_type(v) && jl_is_tuple_type(jl_tparam0(v)))
            return always_occurs_cov(jl_tparam0(v), var, param); // covariant components (compiler §4.9)
        int nparam = jl_is_tuple_type(v) ? 1 : param;
        for (size_t i = 0; i < jl_nparams(v); i++) {
            if (always_occurs_cov(jl_tparam(v, i), var, nparam))
                return 1;
        }
    }
    return 0;
}

static jl_value_t *intersect_unionall(jl_value_t *t, jl_unionall_t *u, jl_stenv_t *e, int8_t R, int param)
{
    jl_value_t *res = NULL;
    jl_savedenv_t se;
    jl_varbinding_t vb = { u->var, u->var->lb, u->var->ub, R, 0, 0, 0, 0, 0, 0, 0, 0,
                           e->invdepth, NULL, e->vars };
    JL_GC_PUSH4(&res, &vb.lb, &vb.ub, &vb.innervars);
    save_env(e, &se, 1);
    int noinv = !var_occurs_invariant(u->body, u->var);
    if (is_leaf_typevar(u->var) && noinv && always_occurs_cov(u->body, u->var, param))
        vb.constraintkind = 1;
    res = intersect_unionall_(t, u, e, R, param, &vb);
    vb.intersected = 1;
    if (vb.limited) {
        // if the environment got too big, avoid tree recursion and propagate the flag
        if (e->vars)
            e->vars->limited = 1;
    }
    else if (res != jl_bottom_type) {
        int constraint1 = vb.constraintkind;
        if (vb.concrete || vb.occurs_inv>1 || (vb.occurs_inv && vb.occurs_cov))
            vb.constraintkind = vb.concrete ? 1 : 2;
        else if (u->var->lb != jl_bottom_type)
            vb.constraintkind = 2;
        else if (vb.occurs_cov && noinv)
            vb.constraintkind = 1;
        int reintersection = constraint1 != vb.constraintkind || vb.concrete;
        if (reintersection) {
            if (constraint1 == 1) {
                vb.lb = vb.var->lb;
                vb.ub = vb.var->ub;
            }
            restore_env(e, &se, vb.constraintkind == 1 ? 1 : 0);
            vb.occurs_cov = vb.occurs_inv = 0;
            res = intersect_unionall_(t, u, e, R, param, &vb);
        }
    }
    free_env(&se);
    JL_GC_POP();
    return res;
}

static jl_value_t *intersect_invariant(jl_value_t *x, jl_value_t *y, jl_stenv_t *e);

// check n = (length of vararg type v)
static int intersect_vararg_length(jl_value_t *v, ssize_t n, jl_stenv_t *e, int8_t R)
{
    jl_value_t *N = jl_unwrap_vararg_num(v);
    // only do the check if N is free in the tuple type's last parameter
    if (N && jl_is_typevar(N)) {
        jl_value_t *len = jl_box_long(n);
        JL_GC_PUSH1(&len);
        jl_value_t *il = R ? intersect_invariant(len, N, e) : intersect_invariant(N, len, e);
        JL_GC_POP();
        if (il == NULL || il == jl_bottom_type)
            return 0;
    }
    return 1;
}

static jl_value_t *intersect_varargs(jl_vararg_t *vmx, jl_vararg_t *vmy, ssize_t offset, jl_stenv_t *e, int param)
{
    // Vararg: covariant in first parameter, invariant in second
    jl_value_t *xp1=jl_unwrap_vararg(vmx), *xp2=jl_unwrap_vararg_num(vmx),
                *yp1=jl_unwrap_vararg(vmy), *yp2=jl_unwrap_vararg_num(vmy);
    // in Vararg{T1} <: Vararg{T2}, need to check subtype twice to
    // simulate the possibility of multiple arguments, which is needed
    // to implement the diagonal rule correctly.
    if (intersect(xp1, yp1, e, param==0 ? 1 : param) == jl_bottom_type)
        return jl_bottom_type;
    jl_value_t *i2=NULL, *ii = intersect(xp1, yp1, e, 1);
    if (ii == jl_bottom_type)
        return jl_bottom_type;
    if (!xp2 && !yp2) {
        if (obviously_egal(xp1, ii))
            ii = (jl_value_t*)vmx;
        else if (obviously_egal(yp1, ii))
            ii = (jl_value_t*)vmy;
        else {
            JL_GC_PUSH1(&ii);
            ii = (jl_value_t*)jl_wrap_vararg(ii, NULL, 1, 0);
            JL_GC_POP();
        }
        return ii;
    }
    JL_GC_PUSH2(&ii, &i2);
    assert(e->Loffset == 0);
    e->Loffset = offset;
    jl_varbinding_t *xb = NULL, *yb = NULL;
    int8_t max_offsetx = 0, max_offsety = 0;
    if (xp2) {
        assert(jl_is_typevar(xp2));
        xb = lookup(e, (jl_tvar_t*)xp2);
        if (xb) xb->intvalued = 1;
        if (xb) max_offsetx = xb->max_offset;
        if (!yp2)
            i2 = bound_var_below((jl_tvar_t*)xp2, xb, e, 0);
    }
    if (yp2) {
        assert(jl_is_typevar(yp2));
        yb = lookup(e, (jl_tvar_t*)yp2);
        if (yb) yb->intvalued = 1;
        if (yb) max_offsety = yb->max_offset;
        if (!xp2)
            i2 = bound_var_below((jl_tvar_t*)yp2, yb, e, 1);
    }
    if (xp2 && yp2) {
        // Vararg{T,N} <: Vararg{T2,N2}; equate N and N2
        i2 = intersect_invariant(xp2, yp2, e);
        if (i2 == NULL || i2 == jl_bottom_type || (jl_is_long(i2) && jl_unbox_long(i2) < 0) ||
            !((jl_is_typevar(i2) && ((jl_tvar_t*)i2)->lb == jl_bottom_type &&
                ((jl_tvar_t*)i2)->ub == (jl_value_t*)jl_any_type) || jl_is_long(i2))) {
            i2 = jl_bottom_type;
        }
    }
    assert(e->Loffset == offset);
    e->Loffset = 0;
    if (i2 == jl_bottom_type) {
        ii = (jl_value_t*)jl_bottom_type;
    }
    else {
        if (xb && !xb->intersected) {
            xb->max_offset = max_offsetx;
            if (offset > xb->max_offset && xb->max_offset >= 0)
                xb->max_offset = offset > 32 ? 32 : offset;
        }
        if (yb && !yb->intersected) {
            yb->max_offset = max_offsety;
            if (-offset > yb->max_offset && yb->max_offset >= 0)
                yb->max_offset = -offset > 32 ? 32 : -offset;
        }
        if (xp2 && obviously_egal(xp1, ii) && obviously_egal(xp2, i2))
            ii = (jl_value_t*)vmx;
        else if (yp2 && obviously_egal(yp1, ii) && obviously_egal(yp2, i2))
            ii = (jl_value_t*)vmy;
        else
            ii = (jl_value_t*)jl_wrap_vararg(ii, i2, 1, 0);
    }
    JL_GC_POP();
    return ii;
}


static jl_value_t *intersect_tuple(jl_datatype_t *xd, jl_datatype_t *yd, jl_stenv_t *e, int param)
{
    size_t lx = jl_nparams(xd), ly = jl_nparams(yd);
    size_t llx = lx, lly = ly;
    if (lx == 0 && ly == 0)
        return (jl_value_t*)yd;
    int vx=0, vy=0;
    jl_vararg_kind_t vvx = lx > 0 ? jl_vararg_kind(jl_tparam(xd, lx-1)) : JL_VARARG_NONE;
    jl_vararg_kind_t vvy = ly > 0 ? jl_vararg_kind(jl_tparam(yd, ly-1)) : JL_VARARG_NONE;
    if (vvx == JL_VARARG_INT)
        llx += jl_unbox_long(jl_unwrap_vararg_num((jl_vararg_t *)jl_tparam(xd, lx-1))) - 1;
    if (vvy == JL_VARARG_INT)
        lly += jl_unbox_long(jl_unwrap_vararg_num((jl_vararg_t *)jl_tparam(yd, ly-1))) - 1;
    if (vvx == JL_VARARG_BOUND && (vvy == JL_VARARG_BOUND || vvy == JL_VARARG_UNBOUND)) {
        jl_value_t *xlen = jl_unwrap_vararg_num((jl_vararg_t*)jl_tparam(xd, lx-1));
        assert(xlen && jl_is_typevar(xlen));
        jl_varbinding_t *xb = lookup(e, (jl_tvar_t*)xlen);
        if (xb && xb->intersected && xb->max_offset > 0) {
            assert(xb->max_offset <= 32);
            llx += xb->max_offset;
        }
    }
    if (vvy == JL_VARARG_BOUND && (vvx == JL_VARARG_BOUND || vvx == JL_VARARG_UNBOUND)) {
        jl_value_t *ylen = jl_unwrap_vararg_num((jl_vararg_t*)jl_tparam(yd, ly-1));
        assert(ylen && jl_is_typevar(ylen));
        jl_varbinding_t *yb = lookup(e, (jl_tvar_t*)ylen);
        if (yb && yb->intersected && yb->max_offset > 0) {
            assert(yb->max_offset <= 32);
            lly += yb->max_offset;
        }
    }

    if ((vvx == JL_VARARG_NONE || vvx == JL_VARARG_INT) &&
        (vvy == JL_VARARG_NONE || vvy == JL_VARARG_INT)) {
        if (llx != lly)
            return jl_bottom_type;
    }

    size_t np = llx > lly ? llx : lly;
    jl_value_t *res = NULL;
    jl_svec_t *p = NULL;
    jl_value_t **params;
    jl_value_t **roots;
    JL_GC_PUSHARGS(roots, np < 64 ? np : 1);
    if (np < 64) {
        params = roots;
    }
    else {
        p = jl_alloc_svec(np);
        roots[0] = (jl_value_t*)p;
        params = jl_svec_data(p);
    }
    size_t i=0, j=0;
    jl_value_t *xi, *yi;
    int isx = 1, isy = 1; // try to reuse the object x or y as res whenever we can (e.g. when it is the supertype) instead of allocating a copy
    while (1) {
        vx = vy = 0;
        xi = i < llx ? jl_tparam(xd, i < lx ? i : lx - 1) : NULL;
        yi = j < lly ? jl_tparam(yd, j < ly ? j : ly - 1) : NULL;
        if (xi == NULL && yi == NULL) {
            assert(i == j && i == np);
            break;
        }
        if (xi && jl_is_vararg(xi)) vx = vvx == JL_VARARG_UNBOUND || (vvx == JL_VARARG_BOUND && i == llx - 1);
        if (yi && jl_is_vararg(yi)) vy = vvy == JL_VARARG_UNBOUND || (vvy == JL_VARARG_BOUND && j == lly - 1);
        if (xi == NULL || yi == NULL) {
            if (vx && intersect_vararg_length(xi, lly+1-llx, e, 0)) {
                np = j;
                p = NULL;
            }
            else if (vy && intersect_vararg_length(yi, llx+1-lly, e, 1)) {
                np = i;
                p = NULL;
            }
            else {
                res = jl_bottom_type;
            }
            break;
        }
        jl_value_t *ii = NULL;
        if (vx && vy) {
            ii = intersect_varargs((jl_vararg_t*)xi,
                                   (jl_vararg_t*)yi,
                                   lly - llx, // xi's offset: {A^n...,Vararg{T,N}} ∩ {Vararg{S,M}}
                                            // {(A∩S)^n...,Vararg{T∩S,N}} plus N = M-n
                                   e,
                                   param);
        }
        else {
            ii = intersect(jl_is_vararg(xi) ? jl_unwrap_vararg(xi) : xi,
                           jl_is_vararg(yi) ? jl_unwrap_vararg(yi) : yi,
                           e,
                           param == 0 ? 1 : param);
        }
        if (ii == jl_bottom_type) {
            if (vx && vy) {
                jl_varbinding_t *xb=NULL, *yb=NULL;
                jl_value_t *xlen = jl_unwrap_vararg_num(xi);
                assert(xlen == NULL || jl_is_typevar(xlen));
                if (xlen) xb = lookup(e, (jl_tvar_t*)xlen);
                jl_value_t *ylen = jl_unwrap_vararg_num(yi);
                assert(ylen == NULL || jl_is_typevar(ylen));
                if (ylen) yb = lookup(e, (jl_tvar_t*)ylen);
                int len = i > j ? i : j;
                if ((xb && jl_is_long(xb->lb) && llx-1+jl_unbox_long(xb->lb) != len) ||
                    (yb && jl_is_long(yb->lb) && lly-1+jl_unbox_long(yb->lb) != len)) {
                    res = jl_bottom_type;
                }
                else {
                    assert(e->Loffset == 0);
                    if (xb) set_var_to_const(xb, jl_box_long(len-llx+1), e, 0);
                    if (yb) set_var_to_const(yb, jl_box_long(len-lly+1), e, 1);
                    np = len;
                    p = NULL;
                }
            }
            else {
                res = jl_bottom_type;
            }
            break;
        }
        isx = isx && ii == xi;
        isy = isy && ii == yi;
        if (p)
            jl_svecset(p, (i > j ? i : j), ii);
        else
            params[i > j ? i : j] = ii;
        if (vx && vy)
            break;
        if (!vx) i++;
        if (!vy) j++;
    }
    // TODO: handle Vararg with explicit integer length parameter
    if (res == NULL) {
        assert(!p || np == jl_svec_len(p));
        isx = isx && lx == np;
        isy = isy && ly == np;
        if (!isx && !isy) {
            // do a more careful check now for equivalence
            if (lx == np) {
                isx = 1;
                for (i = 0; i < np; i++)
                    isx = isx && obviously_egal(params[i], jl_tparam(xd, i));
            }
            if (!isx && ly == np) {
                isy = 1;
                for (i = 0; i < np; i++)
                    isy = isy && obviously_egal(params[i], jl_tparam(yd, i));
            }
        }
        if (isx)
            res = (jl_value_t*)xd;
        else if (isy)
            res = (jl_value_t*)yd;
        else if (p)
            res = jl_apply_tuple_type(p, 1);
        else
            res = jl_apply_tuple_type_v(params, np);
    }
    JL_GC_POP();
    return res;
}

static void flip_vars(jl_stenv_t *e)
{
    jl_varbinding_t *btemp = e->vars;
    while (btemp != NULL) {
        btemp->existential = !btemp->existential;
        btemp = btemp->prev;
    }
}

// intersection where xd nominally inherits from yd
// the instance of the entry for x, when x matches the entry's pattern, else NULL.
// The match is a query of its own: x's variables are black boxes to it.
static jl_value_t *membership_instance(jl_value_t *x, jl_membership_t *en)
{
    int n = 0;
    for (jl_value_t *p = en->member; jl_is_unionall(p); p = ((jl_unionall_t*)p)->body)
        n++;
    jl_value_t **env;
    JL_GC_PUSHARGS(env, n + 1);
    if (!jl_subtype_env(x, en->member, env, n)) {
        JL_GC_POP();
        return NULL;
    }
    env[n] = en->instance;
    jl_value_t *p = en->member;
    for (int k = 0; k < n && env[n] != NULL; k++, p = ((jl_unionall_t*)p)->body) {
        jl_tvar_t *v = ((jl_unionall_t*)p)->var;
        if (jl_is_unionall(env[n]) && ((jl_unionall_t*)env[n])->var == v)
            env[n] = ((jl_unionall_t*)env[n])->body;
        env[n] = jl_substitute_var_nothrow(env[n], v, env[k], 1);
    }
    jl_value_t *inst = env[n] != NULL && jl_instance_holds(env[n], env, n) ? env[n] : NULL;
    JL_GC_POP();
    return inst;
}

// the same, for the one-instance check of a member pattern (datatype.c, compiler §4.6)
jl_value_t *jl_membership_instance(jl_value_t *x, jl_membership_t *en)
{
    return membership_instance(x, en);
}

// The instances of the sets that the set instance `x` joins by the entries on its own TypeName, live
// in the query world: its supertraits' instances at x's parameters (compiler §7.1). Inference reads
// them without an edge, as it reads the declared fields. Empty where x has free variables.
JL_DLLEXPORT jl_value_t *jl_supertrait_instances(jl_value_t *x)
{
    jl_array_t *out = jl_alloc_vec_any(0);
    jl_value_t *inst = NULL;
    JL_GC_PUSH2(&out, &inst);
    if (jl_is_datatype(x) && !jl_has_free_typevars(x)) {
        size_t world = jl_membership_world();
        jl_svec_t *list = jl_typename_memberships(((jl_datatype_t*)x)->name);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (entry_for_value(en) || !entry_live(en, world))
                continue;
            JL_GC_PROMISE_ROOTED(en); // entries are never removed from a TypeName's list
            inst = membership_instance(x, en);
            if (inst != NULL)
                jl_array_ptr_1d_push(out, inst);
        }
    }
    JL_GC_POP();
    return (jl_value_t*)out;
}

// Whether the entry brings a part of the tuple type `x` under `y`, where `x` itself does not match the entry's pattern. Tuple
// types are covariant, so `Tuple{Any}` holds the member `Tuple{Int}`. The pattern's variables have no one value there: the
// instance keeps them, and the caller takes back what the walk bound.
static int entry_holds_part(jl_value_t *x, jl_value_t *member, jl_value_t *instance, jl_value_t *y, jl_stenv_t *e, int R, int param)
{
    if (jl_has_empty_intersection(x, member))
        return 0;
    e->entryinst++;
    jl_value_t *ii = R ? intersect(y, instance, e, param) : intersect(instance, y, e, param);
    e->entryinst--;
    return ii != jl_bottom_type;
}

// x ∩ y for an open set y (R: y is the left side) where the chains missed. As
// intersect_sub_datatype does with a supertype, intersect the instance of each
// live entry of x and of the types on its chain with y: x meets y when one of
// them does. With variables in x the match cannot be decided here, and x is the
// answer when an entry of x's could lead to y (intersection may over-approximate).
// So it is where x is a tuple type and the member a part of it.
static jl_value_t *intersect_membership(jl_datatype_t *x, jl_value_t *y, jl_stenv_t *e, int R, int param)
{
    // inside an invariant parameter two types meet only where they are equal by their declared
    // structure (compiler §4.5, §4.9)
    if (e->noentry)
        return jl_bottom_type;
    // in the could-join mode x meets every set it could join (compiler §4.7)
    if (jl_membership_could_mode())
        return jl_could_join((jl_value_t*)x, y) ? (jl_value_t*)x : jl_bottom_type;
    size_t world = jl_membership_world();
    jl_typename_t *yname = ((jl_datatype_t*)jl_unwrap_unionall(y))->name;
    // a kind of type object meets a set that takes a type value by an entry (§4.10); the kind itself is
    // the answer
    if (jl_is_datatype(jl_unwrap_unionall(y)) && kind_meets_set(x, (jl_datatype_t*)jl_unwrap_unionall(y)))
        return (jl_value_t*)x;
    int ground = !jl_has_free_typevars((jl_value_t*)x);
    jl_value_t *res = jl_bottom_type;
    jl_value_t *inst = NULL;
    jl_svec_t *list = NULL;
    JL_GC_PUSH2(&inst, &list);
    jl_savedenv_t se;
    save_env(e, &se, 1);
    jl_typename_t *vhome = value_entries_home(x);
    int value = vhome != NULL;
    for (jl_datatype_t *xd = x; xd != NULL && xd != jl_any_type && res == jl_bottom_type; xd = value ? NULL : xd->super) {
        list = jl_typename_memberships(value ? vhome : xd->name);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (!entry_counts(en, value, yname, world))
                continue;
            if (!ground) {
                res = (jl_value_t*)x;
                break;
            }
            inst = membership_instance((jl_value_t*)xd, en);
            if (inst == NULL) {
                JL_GC_PROMISE_ROOTED(en); // (entries are never removed from a TypeName's list)
                // (a tuple type holds others of its name: the member may be one of them)
                if (!jl_is_tuple_type(xd) || !entry_holds_part((jl_value_t*)xd, en->member, en->instance, y, e, R, param))
                    continue;
                restore_env(e, &se, 1);
                res = (jl_value_t*)x;
                break;
            }
            e->entryinst++;
            jl_value_t *ii = R ? intersect(y, inst, e, param) : intersect(inst, y, e, param);
            e->entryinst--;
            if (ii != jl_bottom_type) {
                res = (jl_value_t*)x;
                break;
            }
            restore_env(e, &se, 1);
        }
    }
    free_env(&se);
    JL_GC_POP();
    return res;
}

static jl_value_t *intersect_sub_datatype(jl_datatype_t *xd, jl_datatype_t *yd, jl_stenv_t *e, int R, int param)
{
    // attempt to populate additional constraints into `e`
    // if that attempt fails, then return bottom
    // otherwise return xd (finish_unionall will later handle propagating those constraints)
    assert(e->Loffset == 0);
    jl_value_t *isuper = R ? intersect((jl_value_t*)yd, (jl_value_t*)xd->super, e, param) :
                             intersect((jl_value_t*)xd->super, (jl_value_t*)yd, e, param);
    if (isuper == jl_bottom_type)
        return jl_bottom_type;
    return (jl_value_t*)xd;
}

static jl_value_t *intersect_invariant(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    // two types meet inside an invariant parameter where they are equal by their declared structure:
    // no membership entry is consulted (compiler §4.5, §4.9)
    if (e->Loffset == 0 && !jl_has_free_typevars(x) && !jl_has_free_typevars(y)) {
        return (subtype_noentry(x,y) && subtype_noentry(y,x)) ? y : NULL;
    }
    e->invdepth++;
    int depth = e->noentry_depth;
    if (e->noentry++ == 0)
        e->noentry_depth = e->invdepth;
    jl_value_t *ii = intersect(x, y, e, 2);
    e->noentry--;
    e->noentry_depth = depth;
    e->invdepth--;
    if (jl_is_typevar(x) && jl_is_typevar(y) && jl_is_typevar(ii))
        return ii; // skip the following check due to possible circular constraints.
    if (ii == jl_bottom_type) {
        if (!subtype_in_env(x, jl_bottom_type, e))
            return NULL;
        flip_vars(e); flip_offset(e);
        if (!subtype_in_env(y, jl_bottom_type, e)) {
            flip_vars(e); flip_offset(e);
            return NULL;
        }
        flip_vars(e); flip_offset(e);
        return jl_bottom_type;
    }
    jl_savedenv_t se;
    JL_GC_PUSH1(&ii);
    save_env(e, &se, 1);
    int depth2 = e->noentry_depth;
    if (e->noentry++ == 0)
        e->noentry_depth = e->invdepth + 1; // the parameter's own depth, as above
    if (!subtype_in_env_existential(x, y, e))
        ii = NULL;
    else {
        restore_env(e, &se, 1);
        flip_offset(e);
        if (!subtype_in_env_existential(y, x, e))
            ii = NULL;
        flip_offset(e);
    }
    e->noentry--;
    e->noentry_depth = depth2;
    restore_env(e, &se, 1);
    free_env(&se);
    JL_GC_POP();
    return ii;
}

// intersection where x == Type{...} and y is not
static jl_value_t *intersect_type_type(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int8_t R)
{
    assert(e->Loffset == 0);
    jl_value_t *p0 = jl_tparam0(x);
    if (!jl_is_typevar(p0))
        return (jl_typeof(p0) == y) ? x : jl_bottom_type;
    if (!jl_is_kind(y)) return jl_bottom_type;
    if (y == (jl_value_t*)jl_typeofbottom_type && ((jl_tvar_t*)p0)->lb == jl_bottom_type)
        return (jl_value_t*)jl_wrap_Type(jl_bottom_type);
    if (((jl_tvar_t*)p0)->ub == (jl_value_t*)jl_any_type)
        return y;
    return x;
    /*
    jl_value_t *ii = R ? intersect_invariant(y, jl_tparam0(x), e) : intersect_invariant(jl_tparam0(x), y, e);
    // NOTE: we cannot express e.g. DataType ∩ (UnionAll T<:Integer Type{T}), so returning `x`
    // here is a conservative over-estimate.
    if (ii == NULL || ii == jl_bottom_type) return x;
    if (ii == y) return ii;
    return (jl_value_t*)jl_wrap_Type(ii);
    */
}

// cmp <= 0: is x already <= y in this environment
// cmp >= 0: is x already >= y in this environment
static int compareto_var(jl_value_t *x, jl_tvar_t *y, jl_stenv_t *e, int cmp) JL_NOTSAFEPOINT
{
    if (x == (jl_value_t*)y)
        return 1;
    if (!jl_is_typevar(x))
        return 0;
    jl_varbinding_t *xv = lookup(e, (jl_tvar_t*)x);
    if (xv == NULL)
        return 0;
    int ans = 1;
    if (cmp <= 0)
        ans &= compareto_var(xv->ub, y, e, cmp);
    if (cmp >= 0)
        ans &= compareto_var(xv->lb, y, e, cmp);
    return ans;
}

// Check whether the environment already asserts x <: y via recorded bounds.
// This is used to avoid adding redundant constraints that lead to cycles.
// Note this is a semi-predicate: 1 => is a subtype, 0 => unknown
static int subtype_by_bounds(jl_value_t *x, jl_value_t *y, jl_stenv_t *e) JL_NOTSAFEPOINT
{
    if (!jl_is_typevar(x) || !jl_is_typevar(y))
        return 0;
    return compareto_var(x, (jl_tvar_t*)y, e, -1) || compareto_var(y, (jl_tvar_t*)x, e, 1);
}

static int intersect_var_ccheck_in_env(jl_value_t *xlb, jl_value_t *xub, jl_value_t *ylb, jl_value_t *yub, jl_stenv_t *e, int flip)
{
    int easy_check1 = xlb == jl_bottom_type ||
                      yub == (jl_value_t *)jl_any_type ||
                      (e->Loffset == 0 && obviously_in_union(yub, xlb));
    int easy_check2 = ylb == jl_bottom_type ||
                      xub == (jl_value_t *)jl_any_type ||
                      (e->Loffset == 0 && obviously_in_union(xub, ylb));
    int nofree1 = 0, nofree2 = 0;
    if (!easy_check1) {
        nofree1 = !jl_has_free_typevars(xlb) && !jl_has_free_typevars(yub);
        if (nofree1 && e->Loffset == 0) {
            easy_check1 = jl_subtype(xlb, yub);
            if (!easy_check1)
                return 0;
        }
    }
    if (!easy_check2) {
        nofree2 = !jl_has_free_typevars(ylb) && !jl_has_free_typevars(xub);
        if (nofree2 && e->Loffset == 0) {
            easy_check2 = jl_subtype(ylb, xub);
            if (!easy_check2)
                return 0;
        }
    }
    if (easy_check1 && easy_check2)
        return 1;
    int ccheck = 0;
    if ((easy_check1 || nofree1) && (easy_check2 || nofree2)) {
        jl_varbinding_t *vars = e->vars;
        e->vars = NULL;
        ccheck = easy_check1 || subtype_in_env(xlb, yub, e);
        if (ccheck && !easy_check2) {
            flip_offset(e);
            ccheck = subtype_in_env(ylb, xub, e);
            flip_offset(e);
        }
        e->vars = vars;
        return ccheck;
    }
    jl_savedenv_t se;
    save_env(e, &se, 1);
    // first try normal flip.
    if (flip) flip_vars(e);
    ccheck = easy_check1 || subtype_in_env(xlb, yub, e);
    if (ccheck && !easy_check2) {
        flip_offset(e);
        ccheck = subtype_in_env(ylb, xub, e);
        flip_offset(e);
    }
    if (flip) flip_vars(e);
    if (!ccheck) {
        // then try reverse flip.
        restore_env(e, &se, 1);
        if (!flip) flip_vars(e);
        ccheck = easy_check1 || subtype_in_env(xlb, yub, e);
        if (ccheck && !easy_check2) {
            flip_offset(e);
            ccheck = subtype_in_env(ylb, xub, e);
            flip_offset(e);
        }
        if (!flip) flip_vars(e);
    }
    if (!ccheck) {
        // then try existential.
        restore_env(e, &se, 1);
        if (easy_check1)
            ccheck = 1;
        else {
            ccheck = subtype_in_env_existential(xlb, yub, e);
            restore_env(e, &se, 1);
        }
        if (ccheck && !easy_check2) {
            flip_offset(e);
            ccheck = subtype_in_env_existential(ylb, xub, e);
            flip_offset(e);
            restore_env(e, &se, 1);
        }
    }
    free_env(&se);
    return ccheck;
}

static int has_typevar_via_env(jl_value_t *x, jl_tvar_t *t, jl_stenv_t *e)
{
    if (e->Loffset == 0) {
        jl_varbinding_t *temp = e->vars;
        while (temp != NULL) {
            if (temp->var == t)
                break;
            if (temp->lb == temp->ub &&
                temp->lb == (jl_value_t *)t &&
                jl_has_typevar(x, temp->var))
                return 1;
            temp = temp->prev;
        }
    }
    return jl_has_typevar(x, t);
}

// `param` means we are currently looking at a parameter of a type constructor
// (as opposed to being outside any type constructor, or comparing variable bounds).
// this is used to record the positions where type variables occur for the
// diagonal rule (record_var_occurrence).
// x ∩ All{Z, W}: x met with each component in the same environment, and the results'
// intersection in its normal form (compiler §4.9). x is met with the components, never with
// a partial result, so no intersection is built and met again.
static jl_value_t *intersect_with_all(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    int R = !jl_is_all_type(y);                 // the intersection is on the left
    jl_value_t *all = R ? x : y;
    jl_value_t *other = R ? y : x;
    jl_value_t *tup = jl_tparam0(all);
    if (!jl_is_datatype(tup))
        return jl_bottom_type;
    size_t i, n = jl_nparams(tup);
    jl_value_t **rs;
    JL_GC_PUSHARGS(rs, n + 1);
    for (i = 0; i < n; i++) {
        jl_value_t *c = jl_tparam(tup, i);
        rs[i] = R ? intersect(c, other, e, param) : intersect(other, c, e, param);
        if (rs[i] == jl_bottom_type) {
            JL_GC_POP();
            return jl_bottom_type;
        }
    }
    jl_value_t *res = rs[0];
    JL_TRY {
        res = jl_type_all(rs, n);
    }
    JL_CATCH {
        res = rs[0];                            // x ∩ Z covers x ∩ All{Z, W}
    }
    rs[n] = res;
    JL_GC_POP();
    return res;
}

// A closed type with subtypes that may be members of an open set: an abstract type other
// than a tuple type or a type value's
static int meets_open(jl_value_t *t)
{
    jl_datatype_t *d = (jl_datatype_t*)t;
    return d->name->abstract && !jl_is_tuple_type(t) && !jl_is_type_type(t) && !jl_is_all_type(t);
}

// An open set meets a set or an abstract type that no entry relates to it as their
// intersection All{X, T} (compiler §4.7, §4.9): the members of X below T, now or later.
static jl_value_t *meet_open(jl_value_t *x, jl_value_t *y)
{
    jl_value_t *ts[2] = {x, y};
    jl_value_t *r = jl_bottom_type;
    JL_TRY {
        r = jl_type_all(ts, 2);
    }
    JL_CATCH {
        r = jl_bottom_type;
    }
    return r;
}

// Whether two instances of one set with inputs may be at different values of an input (compiler §4.6,
// §4.9): a member has one instance per value of the inputs, so two instances at the same input values
// that differ in another parameter have no common member; at different input values a type may be a
// member of both. An input with a free variable may take a value the other's does not.
static int inputs_may_differ(jl_datatype_t *xd, jl_datatype_t *yd)
{
    uint8_t mask = xd->name->input_params;
    size_t np = jl_nparams(xd);
    for (size_t i = 0; i < np && i < 8; i++) {
        if (!((mask >> i) & 1))
            continue;
        jl_value_t *a = jl_tparam(xd, i), *b = jl_tparam(yd, i);
        if (a == b)
            continue;
        if (jl_has_free_typevars(a) || jl_has_free_typevars(b))
            return 1;
        if (jl_is_type(a) && jl_is_type(b)) {
            if (!(subtype_noentry(a, b) && subtype_noentry(b, a)))
                return 1;
        }
        else if (!jl_egal(a, b)) {
            return 1;
        }
    }
    return 0;
}

static jl_value_t *intersect(jl_value_t *x, jl_value_t *y, jl_stenv_t *e, int param)
{
    if (x == y) return y;
    if (jl_is_typevar(x)) {
        if (jl_is_typevar(y)) {
            jl_varbinding_t *xx = lookup(e, (jl_tvar_t*)x);
            jl_varbinding_t *yy = lookup(e, (jl_tvar_t*)y);
            int R = 0;
            if (xx && yy && var_outside(e, (jl_tvar_t*)x, (jl_tvar_t*)y)) {
                // to preserve variable identities correctly, always accumulate bounds
                // on the outer variable, return the outer variable, and set the inner
                // variable equal to the outer variable.
                jl_value_t *temp; jl_varbinding_t *tvb;
                temp = x; x = y; y = temp;
                tvb = xx; xx = yy; yy = tvb;
                R = 1;
            }
            if (param == 2) {
                jl_value_t *xlb = xx ? xx->lb : ((jl_tvar_t*)x)->lb;
                jl_value_t *xub = xx ? xx->ub : ((jl_tvar_t*)x)->ub;
                jl_value_t *ylb = yy ? yy->lb : ((jl_tvar_t*)y)->lb;
                jl_value_t *yub = yy ? yy->ub : ((jl_tvar_t*)y)->ub;
                if (xx && yy && xx->depth0 != yy->depth0) {
                    record_var_occurrence(xx, e, param);
                    record_var_occurrence(yy, e, param);
                    return subtype_in_env(yy->ub, yy->lb, e) ? y : jl_bottom_type;
                }
                if (xub == xlb && jl_is_typevar(xub)) {
                    record_var_occurrence(xx, e, param);
                    if (y == xub) {
                        record_var_occurrence(yy, e, param);
                        return y;
                    }
                    if (R) flip_offset(e);
                    jl_value_t *res = intersect(xub, y, e, param);
                    if (R) flip_offset(e);
                    return res;
                }
                if (yub == ylb && jl_is_typevar(yub)) {
                    record_var_occurrence(yy, e, param);
                    if (R) flip_offset(e);
                    jl_value_t *res = intersect(x, yub, e, param);
                    if (R) flip_offset(e);
                    return res;
                }
                if (xub == xlb && jl_is_typevar(xub)) {
                    record_var_occurrence(xx, e, param);
                    if (y == xub) {
                        record_var_occurrence(yy, e, param);
                        return y;
                    }
                    if (R) flip_offset(e);
                    jl_value_t *res = intersect(xub, y, e, param);
                    if (R) flip_offset(e);
                    return res;
                }
                if (yub == ylb && jl_is_typevar(yub)) {
                    record_var_occurrence(yy, e, param);
                    if (R) flip_offset(e);
                    jl_value_t *res = intersect(x, yub, e, param);
                    if (R) flip_offset(e);
                    return res;
                }
                record_var_occurrence(xx, e, param);
                record_var_occurrence(yy, e, param);
                int xoffset = R ? -e->Loffset : e->Loffset;
                if (!jl_is_type(ylb) && !jl_is_typevar(ylb)) {
                    if (xx)
                        return set_var_to_const(xx, ylb, e, R);
                    if ((xlb == jl_bottom_type && xub == (jl_value_t*)jl_any_type) || jl_egal(xlb, ylb)) {
                        if (xoffset == 0)
                            return ylb;
                        else if (jl_is_long(ylb)) {
                            if (xoffset > 0)
                                return ylb;
                            else
                                return jl_box_long(jl_unbox_long(ylb) + xoffset);
                        }
                    }
                    return jl_bottom_type;
                }
                if (!jl_is_type(xlb) && !jl_is_typevar(xlb)) {
                    if (yy)
                        return set_var_to_const(yy, xlb, e, !R);
                    if (ylb == jl_bottom_type && yub == (jl_value_t*)jl_any_type) {
                        if (xoffset == 0)
                            return xlb;
                        else if (jl_is_long(xlb)) {
                            if (xoffset < 0)
                                return xlb;
                            else
                                return jl_box_long(jl_unbox_long(ylb) - xoffset);
                        }
                    }
                    return jl_bottom_type;
                }
                int ccheck;
                if (R) flip_offset(e);
                if (xlb == xub && ylb == yub &&
                    jl_has_typevar(xlb, (jl_tvar_t *)y) &&
                    jl_has_typevar(ylb, (jl_tvar_t *)x)) {
                    // special case for e.g.
                    // 1) Val{Y}<:X<:Val{Y} && Val{X}<:Y<:Val{X}
                    // 2) Y<:X<:Y && Val{X}<:Y<:Val{X} => Val{Y}<:Y<:Val{Y}
                    ccheck = 0;
                }
                else if (yub == xub ||
                    (subtype_by_bounds(xlb, yub, e) && subtype_by_bounds(ylb, xub, e))) {
                    ccheck = 1;
                }
                else {
                    // try many subtype check to avoid false `Union{}`
                    ccheck = intersect_var_ccheck_in_env(xlb, xub, ylb, yub, e, R);
                }
                if (R) flip_offset(e);
                if (!ccheck)
                    return jl_bottom_type;
                if ((has_typevar_via_env(xub, (jl_tvar_t*)y, e) || has_typevar_via_env(xub, (jl_tvar_t*)x, e)) &&
                    (has_typevar_via_env(yub, (jl_tvar_t*)x, e) || has_typevar_via_env(yub, (jl_tvar_t*)y, e))) {
                    // TODO: This doesn't make much sense.
                    // circular constraint. the result will be Bottom, but in the meantime
                    // we need to avoid computing intersect(xub, yub) since it won't terminate.
                    return y;
                }
                jl_value_t *ub=NULL, *lb=NULL;
                JL_GC_PUSH2(&lb, &ub);
                int d = xx ? xx->depth0 : yy ? yy->depth0 : 0;
                ub = R ? intersect_aside(yub, xub, e, d) : intersect_aside(xub, yub, e, d);
                if (reachable_var(xlb, (jl_tvar_t*)y, e))
                    lb = ylb;
                else
                    lb = simple_join(xlb, ylb);
                if (yy && xoffset == 0) {
                    yy->lb = lb;
                    if (!reachable_var(ub, (jl_tvar_t*)y, e))
                        yy->ub = ub;
                    assert(yy->ub != y);
                    assert(yy->lb != y);
                }
                if (xx && xoffset == 0 && !reachable_var(y, (jl_tvar_t*)x, e)) {
                    xx->lb = y;
                    xx->ub = y;
                    assert(xx->ub != x);
                }
                JL_GC_POP();
                // Here we always return the shorter `Vararg`'s length.
                return xoffset < 0 ? x : y;
            }
            assert(e->Loffset == 0);
            record_var_occurrence(xx, e, param);
            record_var_occurrence(yy, e, param);
            if (xx && yy && xx->concrete && !yy->concrete) {
                return intersect_var((jl_tvar_t*)x, y, e, R, param);
            }
            return intersect_var((jl_tvar_t*)y, x, e, !R, param);
        }
        record_var_occurrence(lookup(e, (jl_tvar_t*)x), e, param);
        return intersect_var((jl_tvar_t*)x, y, e, 0, param);
    }
    if (jl_is_typevar(y)) {
        record_var_occurrence(lookup(e, (jl_tvar_t*)y), e, param);
        return intersect_var((jl_tvar_t*)y, x, e, 1, param);
    }
    if (e->Loffset == 0 && !jl_has_free_typevars(x) && !jl_has_free_typevars(y)) {
        if (subtype_fresh(x, y, e)) return x;
        if (subtype_fresh(y, x, e)) return y;
    }
    if (jl_is_uniontype(x)) {
        if (obviously_in_union(x, y))
            return y;
        if (jl_is_uniontype(y) && obviously_in_union(y, x))
            return x;
        return intersect_union(y, (jl_uniontype_t*)x, e, 0, param);
    }
    if (jl_is_uniontype(y)) {
        if (obviously_in_union(y, x))
            return x;
        if (jl_is_unionall(x) && (jl_has_free_typevars(x) || jl_has_free_typevars(y)))
            return intersect_unionall(y, (jl_unionall_t*)x, e, 0, param);
        return intersect_union(x, (jl_uniontype_t*)y, e, 1, param);
    }
    if (y == (jl_value_t*)jl_any_type) return x;
    if (x == (jl_value_t*)jl_any_type) return y;
    if (jl_is_unionall(x)) {
        if (jl_is_unionall(y)) {
            jl_value_t *a=NULL, *b=jl_bottom_type, *res=NULL;
            JL_GC_PUSH2(&a, &b);
            jl_savedenv_t se;
            save_env(e, &se, 0);
            a = intersect_unionall(y, (jl_unionall_t*)x, e, 0, param);
            if (jl_is_unionall(a)) {
                jl_unionall_t *ua = (jl_unionall_t*)a;
                if (jl_is_unionall(ua->body)) {
                    jl_unionall_t *ub = (jl_unionall_t*)ua->body;
                    if (jl_has_typevar(ub->var->ub, ua->var) ||
                        jl_has_typevar(ub->var->lb, ua->var)) {
                        restore_env(e, &se, 0); // restore counts
                        b = intersect_unionall(x, (jl_unionall_t*)y, e, 1, param);
                    }
                }
            }
            free_env(&se);
            if (!jl_has_free_typevars(a) && !jl_has_free_typevars(b)) {
                if (subtype_fresh(a, b, e))
                    res = b;
                else if (subtype_fresh(b, a, e))
                    res = a;
            }
            if (!res) res = simple_join(a, b);
            JL_GC_POP();
            return res;
        }
        return intersect_unionall(y, (jl_unionall_t*)x, e, 0, param);
    }
    if (jl_is_unionall(y))
        return intersect_unionall(x, (jl_unionall_t*)y, e, 1, param);
    if (jl_is_datatype(x) && jl_is_datatype(y)) {
        jl_datatype_t *xd = (jl_datatype_t*)x, *yd = (jl_datatype_t*)y;
        if (param < 2 && (jl_is_all_type(x) || jl_is_all_type(y)))
            return intersect_with_all(x, y, e, param);
        if (param < 2) {
            // a type value meets a set by an entry for Type{S} (compiler §4.5)
            if (jl_is_type_type(x)) {
                if (!jl_is_type_type(y))
                    return yd->name->open_set ? intersect_membership(xd, y, e, 0, param)
                                              : intersect_type_type(x, y, e, 0);
            }
            else if (jl_is_type_type(y)) {
                return xd->name->open_set ? intersect_membership(yd, x, e, 1, param)
                                          : intersect_type_type(y, x, e, 1);
            }
        }
        if (xd->name == yd->name) {
            if (jl_is_tuple_type(xd))
                return intersect_tuple(xd, yd, e, param);
            size_t i, np = jl_nparams(xd);
            jl_value_t **newparams;
            JL_GC_PUSHARGS(newparams, np);
            // two instances of a set with inputs (compiler §4.9): where their parameters do not meet,
            // the environment is restored and they may still meet as two sets do
            int inputs = param < 2 && !e->noentry && !e->entryinst && e->Loffset == 0 &&
                         xd->name->open_set && xd->name->input_params != 0;
            jl_savedenv_t se;
            if (inputs)
                save_env(e, &se, 1);
            int isx = 1, isy = 1; // try to reuse the object x or y as res whenever we can (e.g. when it is the supertype) instead of allocating a copy
            for (i = 0; i < np; i++) {
                jl_value_t *xi = jl_tparam(xd, i), *yi = jl_tparam(yd, i);
                // (where a variable meets a parameter of the other type)
                jl_datatype_t *t = jl_is_typevar(yi) ? xd : jl_is_typevar(xi) ? yd : NULL;
                e->made = t != NULL && t->applies_open_bounds ? t : NULL;
                e->made_at = i;
                jl_value_t *ii = intersect_invariant(xi, yi, e);
                e->made = NULL;
                if (ii == NULL)
                    break;
                isx = isx && ii == xi;
                isy = isy && ii == yi;
                newparams[i] = ii;
            }
            if (inputs) {
                jl_value_t *res = NULL;
                if (i < np) {
                    restore_env(e, &se, 1);
                    if (inputs_may_differ(xd, yd))
                        res = meet_open(x, y);
                }
                free_env(&se);
                if (i < np) {
                    JL_GC_POP();
                    return res ? res : jl_bottom_type;
                }
            }
            jl_value_t *res = jl_bottom_type;
            if (i == np) {
                if (!isx && !isy) {
                    // do a more careful check now for equivalence
                    isx = 1;
                    for (i = 0; i < np; i++)
                        isx = isx && obviously_egal(newparams[i], jl_tparam(xd, i));
                    if (!isx) {
                        isy = 1;
                        for (i = 0; i < np; i++)
                            isy = isy && obviously_egal(newparams[i], jl_tparam(yd, i));
                    }
                }
                if (isx)
                    res = x;
                else if (isy)
                    res = y;
                else {
                    int last = jl_set_making_fields(1); // (the meet rests on no membership: meet_substitute)
                    JL_TRY {
                        res = jl_apply_type(xd->name->wrapper, newparams, np);
                    }
                    JL_CATCH {
                        res = jl_bottom_type;
                    }
                    jl_set_making_fields(last);
                }
            }
            JL_GC_POP();
            return res;
        }
        if (param == 2) return jl_bottom_type;
        while (xd != jl_any_type && xd->name != yd->name)
            xd = xd->super;
        if (xd == jl_any_type) {
            xd = (jl_datatype_t*)x;
            while (yd != jl_any_type && yd->name != xd->name)
                yd = yd->super;
            if (yd == jl_any_type) {
                // the chains missed: a membership is a supertype too (compiler §4.5)
                int xo = ((jl_datatype_t*)x)->name->open_set, yo = ((jl_datatype_t*)y)->name->open_set;
                jl_value_t *r = jl_bottom_type;
                if (yo)
                    r = intersect_membership((jl_datatype_t*)x, y, e, 0, param);
                if (r == jl_bottom_type && xo)
                    r = intersect_membership((jl_datatype_t*)y, x, e, 1, param);
                // a set meets a set or an abstract type that no entry relates as their
                // intersection (compiler §4.7, §4.9); a concrete non-member does not meet it
                if (r == jl_bottom_type && param < 2 &&
                    ((xo && (yo || meets_open(y))) || (yo && meets_open(x))))
                    r = meet_open(x, y);
                return r;
            }
            return intersect_sub_datatype((jl_datatype_t*)y, xd, e, 1, param);
        }
        return intersect_sub_datatype((jl_datatype_t*)x, yd, e, 0, param);
    }
    if (jl_egal(x, y)) return y;
    return jl_bottom_type;
}

static int merge_env(jl_stenv_t *e, jl_savedenv_t *me, jl_savedenv_t *se, int count)
{
    if (count == 0) {
        save_env(e, me, 1);
        return 1;
    }
    jl_value_t **merged = NULL;
    jl_value_t **saved = NULL;
    int nroots = 0;
    assert(se->gcframe.nroots == me->gcframe.nroots);
    if (se->gcframe.nroots == JL_GC_ENCODE_PUSHARGS(1)) {
        jl_svec_t *sv = (jl_svec_t*)se->roots[0];
        assert(jl_is_svec(sv));
        saved = jl_svec_data(sv);
        nroots = jl_svec_len(sv);
        sv = (jl_svec_t*)me->roots[0];
        assert(jl_is_svec(sv));
        merged = jl_svec_data(sv);
        assert(nroots == jl_svec_len(sv));
    }
    else {
        saved = se->roots;
        merged = me->roots;
        nroots = JL_GC_DECODE_NROOTS(se->gcframe.nroots);
    }
    assert(nroots == current_env_length(e) * 3);
    assert(nroots % 3 == 0);
    int m = 0, n = 0;
    jl_varbinding_t *v = e->vars;
    while (v != NULL) {
        jl_value_t *b0, *b1, *b2;
        // merge `lb`
        b0 = saved[n];
        b1 = merged[n];
        JL_GC_PROMISE_ROOTED(b1); // clang-sagc doesn't know this came from our GC frame
        b2 = v->lb;
        JL_GC_PROMISE_ROOTED(b2); // clang-sagc doesn't know the fields of this are stack GC roots
        merged[n] = (b1 == b0 || b2 == b0) ? b0 : simple_meet(b1, b2, 0);
        // merge `ub`
        b0 = saved[n+1];
        b1 = merged[n+1];
        JL_GC_PROMISE_ROOTED(b1); // clang-sagc doesn't know this came from our GC frame
        b2 = v->ub;
        JL_GC_PROMISE_ROOTED(b2); // clang-sagc doesn't know the fields of this are stack GC roots
        merged[n+1] = (b1 == b0 || b2 == b0) ? b0 : simple_join(b1, b2);
        // merge `innervars`
        b1 = merged[n+2];
        JL_GC_PROMISE_ROOTED(b1); // clang-sagc doesn't know this came from our GC frame
        b2 = (jl_value_t*)v->innervars;
        JL_GC_PROMISE_ROOTED(b2); // clang-sagc doesn't know the fields of this are stack GC roots
        if (b2 && b1 != b2) {
            if (b1)
                jl_array_ptr_1d_append((jl_array_t*)b1, (jl_array_t*)b2);
            else
                merged[n+2] = b2;
        }
        // merge occurs_inv/cov by max (never decrease)
        if (v->occurs_inv > me->buf[m])
            me->buf[m] = v->occurs_inv;
        if (v->occurs_cov > me->buf[m+1])
            me->buf[m+1] = v->occurs_cov;
        // merge max_offset by min
        if (!v->intersected && v->max_offset < me->buf[m+2])
            me->buf[m+2] = v->max_offset;
        m = m + 3;
        n = n + 3;
        v = v->prev;
    }
    assert(n == nroots); (void)nroots;
    return count + 1;
}

static jl_value_t *intersect_all(jl_value_t *x, jl_value_t *y, jl_stenv_t *e)
{
    e->Runions.depth = 0;
    e->Runions.more = 0;
    e->Runions.used = 0;
    jl_value_t **is;
    JL_GC_PUSHARGS(is, 2);
    jl_savedenv_t se, me;
    save_env(e, &se, 1);
    int niter = 0, total_iter = 0;
    is[0] = intersect(x, y, e, 0); // root
    if (is[0] == jl_bottom_type) {
        restore_env(e, &se, 1);
    }
    else if (!e->emptiness_only && has_next_union_state(e, 1)) {
        niter = merge_env(e, &me, &se, niter);
        restore_env(e, &se, 1);
    }
    while (next_union_state(e, 1)) {
        if (e->emptiness_only && is[0] != jl_bottom_type)
            break;
        e->Runions.depth = 0;
        e->Runions.more = 0;

        is[1] = intersect(x, y, e, 0);
        if (is[1] == jl_bottom_type) {
            restore_env(e, &se, 1);
        }
        else if (niter > 0 || (!e->emptiness_only && has_next_union_state(e, 1))) {
            niter = merge_env(e, &me, &se, niter);
            restore_env(e, &se, 1);
        }
        else {
            assert(is[0] == jl_bottom_type);
        }
        if (is[0] == jl_bottom_type)
            is[0] = is[1];
        else if (is[1] != jl_bottom_type) {
            // TODO: the repeated subtype checks in here can get expensive
            is[0] = jl_type_union(is, 2);
        }
        total_iter++;
        if (has_next_union_state(e, 1) && (niter > 4 || total_iter > 400000)) {
            is[0] = y;
            // we give up precise intersection here, just restore the saved env
            restore_env(e, &se, 1);
            if (niter > 0) {
                free_env(&me);
                niter = 0;
            }
            break;
        }
    }
    if (niter) {
        restore_env(e, &me, 1);
        free_env(&me);
    }
    free_env(&se);
    JL_GC_POP();
    return is[0];
}

// type intersection entry points

static jl_value_t *intersect_types_(jl_value_t *x, jl_value_t *y, int emptiness_only, int entryinst)
{
    jl_stenv_t e;
    if (obviously_disjoint(x, y, 0))
        return jl_bottom_type;
    if (jl_is_dispatch_tupletype(x) || jl_is_dispatch_tupletype(y)) {
        if (jl_subtype(x, y))
            return x;
        else if (jl_subtype(y, x))
            return y;
        else
            return jl_bottom_type;
    }
    init_stenv(&e, NULL, 0);
    e.intersection = e.ignore_free = 1;
    e.emptiness_only = emptiness_only;
    e.entryinst = entryinst;
    jl_value_t *ans = intersect_all(x, y, &e);
    free_stenv(&e);
    return ans;
}

static jl_value_t *intersect_types(jl_value_t *x, jl_value_t *y, int emptiness_only)
{
    return intersect_types_(x, y, emptiness_only, 0);
}

// The intersection of entries, each a member with its instance (one instance per member, compiler §4.6):
// an instance of a set is paired with another parameter by parameter, as intersect_membership pairs an
// entry's instance with the set asked about, so two instances that differ in an input do not meet here as
// two sets do (§4.9): a member is in the instance its entry names.
JL_DLLEXPORT jl_value_t *jl_entry_intersection(jl_value_t *x, jl_value_t *y)
{
    return intersect_types_(x, y, 0, 1);
}

JL_DLLEXPORT jl_value_t *jl_intersect_types(jl_value_t *x, jl_value_t *y)
{
    return intersect_types(x, y, 0);
}

// TODO: this can probably be done more efficiently
JL_DLLEXPORT int jl_has_empty_intersection(jl_value_t *x, jl_value_t *y)
{
    return intersect_types(x, y, 1) == jl_bottom_type;
}

// return a SimpleVector of all vars from UnionAlls wrapping a given type
jl_svec_t *jl_outer_unionall_vars(jl_value_t *u)
{
    int ntvars = jl_subtype_env_size((jl_value_t*)u);
    jl_svec_t *vec = jl_alloc_svec_uninit(ntvars);
    jl_unionall_t *ua = (jl_unionall_t*)u;
    int i;
    for (i = 0; i < ntvars; i++) {
        assert(jl_is_unionall(ua));
        jl_svecset(vec, i, ua->var);
        ua = (jl_unionall_t*)ua->body;
    }
    return vec;
}

// For (possibly unions or unionalls of) tuples `a` and `b`, return the tuple of
// pointwise unions. Note that this may in general be wider than `Union{a,b}`.
// If `a` and `b` are not (non va-)tuples of equal length (or unions or unionalls
// of such), return NULL.
static jl_value_t *switch_union_tuple(jl_value_t *a, jl_value_t *b)
{
    if (jl_is_unionall(a)) {
        jl_unionall_t *ua = (jl_unionall_t*)a;
        if (jl_is_unionall(b)) {
            jl_unionall_t *ub = (jl_unionall_t*)b;
            if (ub->var->lb == ua->var->lb && ub->var->ub == ua->var->ub) {
                jl_value_t *ub2 = jl_instantiate_unionall(ub, (jl_value_t*)ua->var);
                jl_value_t *ans = NULL;
                JL_GC_PUSH2(&ub2, &ans);
                ans = switch_union_tuple(ua->body, ub2);
                if (ans != NULL)
                    ans = jl_type_unionall(ua->var, ans);
                JL_GC_POP();
                return ans;
            }
        }
        jl_value_t *ans = switch_union_tuple(ua->body, b);
        if (ans == NULL)
            return NULL;
        JL_GC_PUSH1(&ans);
        ans = jl_type_unionall(ua->var, ans);
        JL_GC_POP();
        return ans;
    }
    if (jl_is_unionall(b)) {
        jl_value_t *ans = switch_union_tuple(a, ((jl_unionall_t*)b)->body);
        if (ans == NULL)
            return NULL;
        JL_GC_PUSH1(&ans);
        ans = jl_type_unionall(((jl_unionall_t*)b)->var, ans);
        JL_GC_POP();
        return ans;
    }
    if (jl_is_uniontype(a)) {
        a = switch_union_tuple(((jl_uniontype_t*)a)->a, ((jl_uniontype_t*)a)->b);
        if (a == NULL)
            return NULL;
        JL_GC_PUSH1(&a);
        jl_value_t *ans = switch_union_tuple(a, b);
        JL_GC_POP();
        return ans;
    }
    if (jl_is_uniontype(b)) {
        b = switch_union_tuple(((jl_uniontype_t*)b)->a, ((jl_uniontype_t*)b)->b);
        if (b == NULL)
            return NULL;
        JL_GC_PUSH1(&b);
        jl_value_t *ans = switch_union_tuple(a, b);
        JL_GC_POP();
        return ans;
    }
    if (!jl_is_tuple_type(a) || !jl_is_tuple_type(b)) {
        return NULL;
    }
    if (jl_nparams(a) != jl_nparams(b) || jl_is_va_tuple((jl_datatype_t*)a) ||
            jl_is_va_tuple((jl_datatype_t*)b)) {
        return NULL;
    }
    jl_svec_t *vec = jl_alloc_svec(jl_nparams(a));
    JL_GC_PUSH1(&vec);
    for (int i = 0; i < jl_nparams(a); i++) {
        jl_value_t *ts[2];
        ts[0] = jl_tparam(a, i);
        ts[1] = jl_tparam(b, i);
        jl_svecset(vec, i, jl_type_union(ts, 2));
    }
    jl_value_t *ans = jl_apply_tuple_type(vec, 1);
    JL_GC_POP();
    return ans;
}

// `a` might have a non-empty intersection with some concrete type b even if !(a<:b) and !(b<:a)
// For example a=`Tuple{Type{<:Vector}}` and b=`Tuple{DataType}`
// TODO: this query is partly available memoized as jl_type_equality_is_identity
static int might_intersect_concrete(jl_value_t *a)
{
    if (jl_is_unionall(a))
        a = jl_unwrap_unionall(a);
    if (jl_is_typevar(a))
        return 1; // (maybe)
    if (jl_is_uniontype(a))
        return might_intersect_concrete(((jl_uniontype_t*)a)->a) ||
               might_intersect_concrete(((jl_uniontype_t*)a)->b);
    if (jl_is_vararg(a))
        return might_intersect_concrete(jl_unwrap_vararg(a));
    if (jl_is_type_type(a))
        return 1;
    if (jl_is_datatype(a)) {
        // an open set's members are exactly its concrete subtypes-to-come — a query tuple
        // naming one must not be dismissed as unable to meet a concrete.
        // (The subtype_env fast path above still answers direct members by
        // subtype; this arm is the composed/transitive route's conservativity,
        // intersected down by the entry arms below. Closed world unaffected.) Nor one that
        // names an intersection of sets.
        if (((jl_datatype_t*)a)->name->open_set || jl_is_all_type(a))
            return 1;
        int tpl = jl_is_tuple_type(a);
        int i, n = jl_nparams(a);
        for (i = 0; i < n; i++) {
            jl_value_t *p = jl_tparam(a, i);
            if (jl_is_typevar(p))
                return 1;
            if (tpl && p == jl_bottom_type)
                return 1;
            if (tpl && might_intersect_concrete(p))
                return 1;
        }
    }
    return 0;
}

// sets *issubty to 1 iff `a` is a subtype of `b`
jl_value_t *jl_type_intersection_env_s(jl_value_t *a, jl_value_t *b, jl_svec_t **penv, int *issubty)
{
    if (issubty) *issubty = 0;
    if (obviously_disjoint(a, b, 0)) {
        if (issubty && a == jl_bottom_type) *issubty = 1;
        return jl_bottom_type;
    }
    int szb = jl_subtype_env_size(b);
    int sz = 0, i = 0;
    jl_value_t **env, **ans;
    JL_GC_PUSHARGS(env, szb+1);
    ans = &env[szb];
    *ans = jl_bottom_type;
    int lta = jl_is_concrete_type(a);
    int ltb = jl_is_concrete_type(b);
    if (jl_subtype_env(a, b, env, szb)) {
        *ans = a; sz = szb;
        if (issubty) *issubty = 1;
    }
    // else if (lta && ltb) { // !jl_type_equality_is_identity known in this case because obviously_disjoint returned false
    //     goto bot;
    // }
    else if (jl_subtype(b, a)) {
        *ans = b;
    }
    else {
        // TODO: these tests could probably be ordered better with above
        if (lta && !might_intersect_concrete(b))
            goto bot;
        if (ltb && !might_intersect_concrete(a))
            goto bot;
        jl_stenv_t e;
        init_stenv(&e, NULL, 0);
        e.intersection = e.ignore_free = 1;
        e.envout = env;
        if (szb)
            memset(env, 0, szb*sizeof(void*));
        e.envsz = szb;
        *ans = intersect_all(a, b, &e);
        free_stenv(&e);
        if (*ans == jl_bottom_type) goto bot;
        // TODO: code dealing with method signatures is not able to handle unions, so if
        // `a` and `b` are both tuples, we need to be careful and may not return a union,
        // even if `intersect` produced one
        int env_from_subtype = 1;
        if (jl_is_tuple_type(jl_unwrap_unionall(a)) && jl_is_tuple_type(jl_unwrap_unionall(b)) &&
            !jl_is_datatype(jl_unwrap_unionall(*ans))) {
            jl_value_t *ans_unwrapped = jl_unwrap_unionall(*ans);
            JL_GC_PUSH1(&ans_unwrapped);
            if (jl_is_uniontype(ans_unwrapped)) {
                ans_unwrapped = switch_union_tuple(((jl_uniontype_t*)ans_unwrapped)->a, ((jl_uniontype_t*)ans_unwrapped)->b);
                if (ans_unwrapped != NULL) {
                    *ans = jl_rewrap_unionall_(ans_unwrapped, *ans);
                }
            }
            JL_GC_POP();
            if (!jl_is_datatype(jl_unwrap_unionall(*ans))) {
                *ans = b;
                env_from_subtype = 0;
            }
        }
        if (env_from_subtype) {
            sz = szb;
            // TODO: compute better `env` directly during intersection.
            // for now, we attempt to compute env by using subtype on the intersection result
            if (szb > 0 && !jl_types_equal(b, (jl_value_t*)jl_type_type)) {
                if (!jl_subtype_env(*ans, b, env, szb)) {
                    sz = 0;
                }
            }
        }
    }
    if (sz == 0 && szb > 0) {
        jl_unionall_t *ub = (jl_unionall_t*)b;
        while (jl_is_unionall(ub)) {
            env[i++] = (jl_value_t*)ub->var;
            ub = (jl_unionall_t*)ub->body;
        }
        sz = szb;
    }
    if (penv) {
        jl_svec_t *e = jl_alloc_svec(sz);
        for (i = 0; i < sz; i++) {
            assert(env[i]);
            jl_svecset(e, i, env[i]);
        }
        *penv = e;
    }
 bot:
    JL_GC_POP();
    return *ans;
}

jl_value_t *jl_type_intersection_env(jl_value_t *a, jl_value_t *b, jl_svec_t **penv)
{
    return jl_type_intersection_env_s(a, b, penv, NULL);
}

JL_DLLEXPORT jl_value_t *jl_type_intersection(jl_value_t *a, jl_value_t *b)
{
    return jl_type_intersection_env(a, b, NULL);
}

JL_DLLEXPORT jl_svec_t *jl_type_intersection_with_env(jl_value_t *a, jl_value_t *b)
{
    jl_svec_t *env = jl_emptysvec;
    jl_value_t *ti = NULL;
    JL_GC_PUSH2(&env, &ti);
    ti = jl_type_intersection_env(a, b, &env);
    jl_svec_t *pair = jl_svec2(ti, env);
    JL_GC_POP();
    return pair;
}

int jl_subtype_matching(jl_value_t *a, jl_value_t *b, jl_svec_t **penv)
{
    int szb = penv ? jl_subtype_env_size(b) : 0;
    if (szb == 0)
        return jl_subtype_env(a, b, NULL, szb);

    jl_value_t **env;
    JL_GC_PUSHARGS(env, szb);
    int sub = jl_subtype_env(a, b, env, szb);
    if (sub) {
        // copy env to svec for return
        int i = 0;
        jl_svec_t *e = jl_alloc_svec(szb);
        for (i = 0; i < szb; i++) {
            assert(env[i]);
            jl_svecset(e, i, env[i]);
        }
        *penv = e;
    }
    JL_GC_POP();
    return sub;
}

// type utils
static void check_diagonal(jl_value_t *t, jl_varbinding_t *troot, int param)
{
    if (jl_is_uniontype(t)) {
        int i, len = 0;
        jl_varbinding_t *v;
        for (v = troot; v != NULL; v = v->prev)
            len++;
        int8_t *occurs = (int8_t *)alloca(len);
        for (v = troot, i = 0; v != NULL; v = v->prev, i++)
            occurs[i] = v->occurs_inv | (v->occurs_cov << 2);
        check_diagonal(((jl_uniontype_t *)t)->a, troot, param);
        for (v = troot, i = 0; v != NULL; v = v->prev, i++) {
            int8_t occurs_inv = occurs[i] & 3;
            int8_t occurs_cov = occurs[i] >> 2;
            occurs[i] = v->occurs_inv | (v->occurs_cov << 2);
            v->occurs_inv = occurs_inv;
            v->occurs_cov = occurs_cov;
        }
        check_diagonal(((jl_uniontype_t *)t)->b, troot, param);
        for (v = troot, i = 0; v != NULL; v = v->prev, i++) {
            if (v->occurs_inv < (occurs[i] & 3))
                v->occurs_inv = occurs[i] & 3;
            if (v->occurs_cov < (occurs[i] >> 2))
                v->occurs_cov = occurs[i] >> 2;
        }
    }
    else if (jl_is_unionall(t)) {
        assert(troot != NULL);
        jl_varbinding_t *v1 = troot, *v2 = troot->prev;
        while (v2 != NULL) {
            if (v2->var == ((jl_unionall_t *)t)->var) {
                v1->prev = v2->prev;
                break;
            }
            v1 = v2;
            v2 = v2->prev;
        }
        check_diagonal(((jl_unionall_t *)t)->body, troot, param);
        v1->prev = v2;
    }
    else if (jl_is_datatype(t)) {
        int nparam = jl_is_tuple_type(t) ? 1 : 2;
        if (nparam < param) nparam = param;
        for (size_t i = 0; i < jl_nparams(t); i++) {
            check_diagonal(jl_tparam(t, i), troot, nparam);
        }
    }
    else if (jl_is_vararg(t)) {
        jl_value_t *T = jl_unwrap_vararg(t);
        jl_value_t *N = jl_unwrap_vararg_num(t);
        int n = (N && jl_is_long(N)) ? jl_unbox_long(N) : 2;
        if (T && n > 0) check_diagonal(T, troot, param);
        if (T && n > 1) check_diagonal(T, troot, param);
        if (N)          check_diagonal(N, troot, 2);
    }
    else if (jl_is_typevar(t)) {
        jl_varbinding_t *v = troot;
        for (; v != NULL; v = v->prev) {
            if (v->var == (jl_tvar_t *)t) {
                if (param == 1 && v->occurs_cov < 2) v->occurs_cov++;
                if (param == 2 && v->occurs_inv < 2) v->occurs_inv++;
                break;
            }
        }
        if (v == NULL)
            check_diagonal(((jl_tvar_t *)t)->ub, troot, 0);
    }
}

static jl_value_t *insert_nondiagonal(jl_value_t *type, jl_varbinding_t *troot, int widen2ub)
{
    if (jl_is_typevar(type)) {
        int concretekind = widen2ub > 1 ? 0 : 1;
        jl_varbinding_t *v = troot;
        for (; v != NULL; v = v->prev) {
            if (v->occurs_inv == 0 &&
                v->occurs_cov > concretekind &&
                v->var == (jl_tvar_t *)type)
                break;
        }
        if (v != NULL) {
            if (widen2ub) {
                type = insert_nondiagonal(((jl_tvar_t *)type)->ub, troot, 2);
            }
            else {
                // we must replace each covariant occurrence of newvar with a different newvar2<:newvar (diagonal rule)
                if (v->innervars == NULL)
                    v->innervars = jl_alloc_array_1d(jl_array_any_type, 0);
                jl_value_t *newvar = NULL, *lb = v->var->lb, *ub = (jl_value_t *)v->var;
                jl_array_t *innervars = v->innervars;
                JL_GC_PUSH4(&newvar, &lb, &ub, &innervars);
                newvar = (jl_value_t *)jl_new_typevar(v->var->name, lb, ub);
                jl_array_ptr_1d_push(innervars, newvar);
                JL_GC_POP();
                type = newvar;
            }
        }
    }
    else if (jl_is_unionall(type)) {
        jl_value_t *body = ((jl_unionall_t*)type)->body;
        jl_tvar_t *var = ((jl_unionall_t*)type)->var;
        jl_varbinding_t *v = troot;
        for (; v != NULL; v = v->prev) {
            if (v->var == var)
                break;
        }
        if (v) v->var = NULL; // Temporarily remove `type->var` from binding list.
        jl_value_t *newbody = insert_nondiagonal(body, troot, widen2ub);
        if (v) v->var = var; // And restore it after inner insertation.
        jl_value_t *newvar = NULL;
        JL_GC_PUSH3(&newbody, &newvar, &type);
        if (body == newbody || jl_has_typevar(newbody, var)) {
            if (body != newbody)
                type = jl_new_struct(jl_unionall_type, var, newbody);
            // n.b. we do not widen lb, since that would be the wrong direction
            newvar = insert_nondiagonal(var->ub, troot, widen2ub);
            if (newvar != var->ub) {
                newvar = (jl_value_t*)jl_new_typevar(var->name, var->lb, newvar);
                newbody = jl_apply_type1(type, newvar);
                type = jl_type_unionall((jl_tvar_t*)newvar, newbody);
            }
        }
        JL_GC_POP();
    }
    else if (jl_is_uniontype(type)) {
        jl_value_t *a = ((jl_uniontype_t*)type)->a;
        jl_value_t *b = ((jl_uniontype_t*)type)->b;
        jl_value_t *newa = NULL;
        jl_value_t *newb = NULL;
        JL_GC_PUSH2(&newa, &newb);
        newa = insert_nondiagonal(a, troot, widen2ub);
        newb = insert_nondiagonal(b, troot, widen2ub);
        if (newa != a || newb != b)
            type = simple_union(newa, newb);
        JL_GC_POP();
    }
    else if (jl_is_vararg(type)) {
        // As for Vararg we'd better widen it's var to ub as otherwise they are still diagonal
        jl_value_t *t = jl_unwrap_vararg(type);
        jl_value_t *n = jl_unwrap_vararg_num(type);
        if (widen2ub == 0)
            widen2ub = !(n && jl_is_long(n)) || jl_unbox_long(n) > 1;
        jl_value_t *newt = insert_nondiagonal(t, troot, widen2ub);
        if (t != newt) {
            JL_GC_PUSH1(&newt);
            type = (jl_value_t *)jl_wrap_vararg(newt, n, 0, 0);
            JL_GC_POP();
        }
    }
    else if (jl_is_datatype(type)) {
        if (jl_is_tuple_type(type)) {
            jl_svec_t *newparams = NULL;
            jl_value_t *newelt = NULL;
            JL_GC_PUSH2(&newparams, &newelt);
            for (size_t i = 0; i < jl_nparams(type); i++) {
                jl_value_t *elt = jl_tparam(type, i);
                newelt = insert_nondiagonal(elt, troot, widen2ub);
                if (elt != newelt) {
                    if (!newparams)
                        newparams = jl_svec_copy(((jl_datatype_t*)type)->parameters);
                    jl_svecset(newparams, i, newelt);
                }
            }
            if (newparams)
                type = (jl_value_t*)jl_apply_tuple_type(newparams, 1);
            JL_GC_POP();
        }
    }
    return type;
}

static jl_value_t *_widen_diagonal(jl_value_t *t, jl_varbinding_t *troot) {
    check_diagonal(t, troot, 0);
    int any_concrete = 0;
    for (jl_varbinding_t *v = troot; v != NULL; v = v->prev)
        any_concrete |= v->occurs_cov > 1 && v->occurs_inv == 0;
    if (!any_concrete)
        return t; // no diagonal
    return insert_nondiagonal(t, troot, 0);
}

static jl_value_t *widen_diagonal(jl_value_t *t, jl_unionall_t *u, jl_varbinding_t *troot)
{
    jl_varbinding_t vb = { u->var, NULL, NULL, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, troot };
    jl_value_t *nt = NULL;
    JL_GC_PUSH2(&vb.innervars, &nt);
    if (jl_is_unionall(u->body))
        nt = widen_diagonal(t, (jl_unionall_t *)u->body, &vb);
    else
        nt = _widen_diagonal(t, &vb);
    if (vb.innervars != NULL) {
        for (size_t i = 0; i < jl_array_nrows(vb.innervars); i++) {
            jl_tvar_t *var = (jl_tvar_t*)jl_array_ptr_ref(vb.innervars, i);
            nt = jl_type_unionall(var, nt);
        }
    }
    JL_GC_POP();
    return nt;
}

JL_DLLEXPORT jl_value_t *jl_widen_diagonal(jl_value_t *t, jl_unionall_t *ua)
{
    return widen_diagonal(t, ua, NULL);
}

// specificity comparison
static int count_missing_wrap(jl_value_t *x, jl_typeenv_t *env)
{
    if (!jl_has_free_typevars(x))
        return 0;
    jl_typeenv_t *wrapped = NULL;
    int count = 0;
    for (jl_typeenv_t *env2 = env; env2 != NULL; env2 = env2->prev) {
        int need_wrap = 0;
        for (jl_typeenv_t *env3 = wrapped; env3 != NULL && need_wrap == 0; env3 = env3->prev) {
            if (env3->var == env2->var)
                need_wrap = -1;
            else if (jl_has_typevar(env3->var->lb, env2->var) || jl_has_typevar(env3->var->ub, env2->var))
                need_wrap = 1;
        }
        need_wrap = need_wrap == 0 ? jl_has_typevar(x, env2->var) :
                    need_wrap == -1 ? 0 : 1;
        if (need_wrap) {
            count++;
            jl_typeenv_t *newenv = (jl_typeenv_t*)alloca(sizeof(jl_typeenv_t));
            newenv->var = env2->var;
            newenv->val = NULL;
            newenv->prev = wrapped;
            wrapped = newenv;
        }
    }
    return count;
}

static int obvious_subtype_msp(jl_value_t *x, jl_value_t *y, jl_value_t *y0, int *subtype, int wrapx, int wrapy)
{
    if (wrapx != 0 || wrapy != 0) {
        int wrap_count = wrapx - wrapy;
        while (wrap_count > 0 && jl_is_unionall(y))
        {
            y = ((jl_unionall_t*)y)->body;
            wrap_count--;
        }
        while (wrap_count < 0 && jl_is_unionall(x))
        {
            x = ((jl_unionall_t*)x)->body;
            wrap_count++;
        }
        if (wrap_count > 0) {
            if (obvious_subtype(jl_unwrap_unionall(x), y, y0, subtype) && !*subtype)
                return 1;
            return 0;
        }
    }
    return obvious_subtype(x, y, y0, subtype);
}

static int eq_msp(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, jl_typeenv_t *env)
{
    if (!(jl_is_type(a) || jl_is_typevar(a)) ||
        !(jl_is_type(b) || jl_is_typevar(b)))
        return jl_egal(a, b);
    if (a == b) // assume the TypeVar env is the same??
        return 1;
    if (jl_typeof(a) == jl_typeof(b) && jl_types_egal(a, b))
        return 1;
    if (obviously_unequal(a, b))
        return 0;
    // the following is an interleaved version of:
    //   return jl_type_equal(a, b)
    // where we try to do the fast checks before the expensive ones
    if (jl_is_datatype(a) && !jl_is_concrete_type(b)) {
        // if one type looks simpler, check it on the right
        // first in order to reject more quickly.
        jl_value_t *temp = a;
        a = b;
        b = temp;
    }
    int wrapa = count_missing_wrap(a, env);
    int wrapb = count_missing_wrap(b, env);
    // first check if a <: b has an obvious answer
    int subtype_ab = 2;
    if (b == (jl_value_t*)jl_any_type || a == jl_bottom_type) {
        subtype_ab = 1;
    }
    else if (obvious_subtype_msp(a, b, b0, &subtype_ab, wrapa, wrapb)) {
#ifdef NDEBUG
        if (subtype_ab == 0)
            return 0;
#endif
    }
    else {
        subtype_ab = 3;
    }
    // next check if b <: a has an obvious answer
    int subtype_ba = 2;
    if (a == (jl_value_t*)jl_any_type || b == jl_bottom_type) {
        subtype_ba = 1;
    }
    else if (obvious_subtype_msp(b, a, a0, &subtype_ba, wrapb, wrapa)) {
#ifdef NDEBUG
        if (subtype_ba == 0)
            return 0;
#endif
    }
    else {
        subtype_ba = 3;
    }
    // finally, do full subtyping for any inconclusive test
    JL_GC_PUSH2(&a, &b);
    jl_typeenv_t *env2 = env;
    while (env2 != NULL) {
        a = jl_type_unionall(env2->var, a);
        b = jl_type_unionall(env2->var, b);
        env2 = env2->prev;
    }
    jl_stenv_t e;
#ifdef NDEBUG
    if (subtype_ab != 1)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(a, b, &e, 0);
        assert(subtype_ab == 3 || subtype_ab == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ab != 0 && subtype_ab != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ab = subtype;
#ifdef NDEBUG
        if (subtype_ab == 0) {
            JL_GC_POP();
            return 0;
        }
#endif
    }
#ifdef NDEBUG
    if (subtype_ba != 1)
#endif
    {
        init_stenv(&e, NULL, 0);
        int subtype = forall_exists_subtype(b, a, &e, 0);
        assert(subtype_ba == 3 || subtype_ba == subtype || jl_has_free_typevars(a) || jl_has_free_typevars(b));
#ifndef NDEBUG
        if (subtype_ba != 0 && subtype_ba != 1) // ensures that running in a debugger doesn't change the result
#endif
        subtype_ba = subtype;
    }
    JL_GC_POP();
    // all tests successful
    return subtype_ab && subtype_ba;
}

static int sub_msp(jl_value_t *x, jl_value_t *y, jl_value_t *y0, jl_typeenv_t *env)
{
    jl_stenv_t e;
    if (y == (jl_value_t*)jl_any_type || x == jl_bottom_type)
        return 1;
    if (x == y ||
        (jl_typeof(x) == jl_typeof(y) &&
         (jl_is_unionall(y) || jl_is_uniontype(y)) &&
         jl_types_egal(x, y))) {
        return 1;
    }
    int obvious_sub = 2;
    int wrapx = count_missing_wrap(x, env);
    int wrapy = count_missing_wrap(y, env);
    if (obvious_subtype_msp(x, y, y0, &obvious_sub, wrapx, wrapy)) {
#ifdef NDEBUG
        return obvious_sub;
#endif
    }
    else {
        obvious_sub = 3;
    }
    JL_GC_PUSH2(&x, &y);
    while (env != NULL) {
        if (jl_is_type(x) || jl_is_typevar(x))
            x = jl_type_unionall(env->var, x);
        if (jl_is_type(y) || jl_is_typevar(y))
            y = jl_type_unionall(env->var, y);
        env = env->prev;
    }
    init_stenv(&e, NULL, 0);
    int subtype = forall_exists_subtype(x, y, &e, 0);
    assert(obvious_sub == 3 || obvious_sub == subtype || jl_has_free_typevars(x) || jl_has_free_typevars(y));
#ifndef NDEBUG
    if (obvious_sub == 0 || obvious_sub == 1)
        subtype = obvious_sub; // this ensures that running in a debugger doesn't change the result
#endif
    JL_GC_POP();
    return subtype;
}

static int type_morespecific_(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, int invariant, jl_typeenv_t *env);

static int num_occurs(jl_tvar_t *v, jl_typeenv_t *env);

static jl_value_t *nth_tuple_elt(jl_datatype_t *t JL_PROPAGATES_ROOT, size_t i) JL_NOTSAFEPOINT
{
    size_t len = jl_nparams(t);
    if (len == 0)
        return NULL;
    if (i < len-1)
        return jl_tparam(t, i);
    jl_value_t *last = jl_unwrap_unionall(jl_tparam(t, len-1));
    if (jl_is_vararg(last)) {
        jl_value_t *n = jl_unwrap_vararg_num(last);
        if (n && jl_is_long(n) && i >= len-1+jl_unbox_long(n))
            return NULL;
        return jl_unwrap_vararg(last);
    }
    if (i == len-1)
        return jl_tparam(t, i);
    return NULL;
}

static int tuple_morespecific(jl_datatype_t *cdt, jl_datatype_t *pdt, jl_value_t *c0, jl_value_t *p0, int invariant, jl_typeenv_t *env)
{
    size_t plen = jl_nparams(pdt);
    if (plen == 0) return 0;
    size_t clen = jl_nparams(cdt);
    if (clen == 0) return 1;
    int i = 0;
    jl_value_t *clast = jl_tparam(cdt,clen-1);
    jl_vararg_kind_t ckind = jl_vararg_kind(clast);
    int cva = ckind > JL_VARARG_INT;
    int pva = jl_vararg_kind(jl_tparam(pdt,plen-1)) > JL_VARARG_INT;
    int cdiag = 0, pdiag = 0;
    int some_morespecific = 0;
    while (1) {
        if (cva && pva && i >= clen && i >= plen)
            break;

        jl_value_t *ce = nth_tuple_elt(cdt, i);
        jl_value_t *pe = nth_tuple_elt(pdt, i);

        if (ce == NULL) {
            if (pe == NULL) break;
            return 1;
        }
        if (pe == NULL) {
            if (!cva && !some_morespecific)
                return 0;
            break;
        }

        if (type_morespecific_(pe, ce, p0, c0, invariant, env)) {
            assert(!type_morespecific_(ce, pe, c0, p0, invariant, env));
            return 0;
        }

        if (!cdiag && jl_is_typevar(ce) && num_occurs((jl_tvar_t*)ce,env) > 1)
            cdiag = 1;
        if (!pdiag && jl_is_typevar(pe) && num_occurs((jl_tvar_t*)pe,env) > 1)
            pdiag = 1;

        // in Tuple{a,b...} and Tuple{c,d...} allow b and d to be disjoint
        if (cva && pva && i >= clen-1 && i >= plen-1 && (some_morespecific || (cdiag && !pdiag)))
            return 1;

        int cms = type_morespecific_(ce, pe, c0, p0, invariant, env);

        if (!cms && !sub_msp(ce, pe, p0, env)) {
            /*
              A bound vararg tuple can be more specific despite disjoint elements in order to
              preserve transitivity. For example in
              A = Tuple{Array{T,N}, Vararg{Int,N}} where {T,N}
              B = Tuple{Array, Int}
              C = Tuple{AbstractArray, Int, Array}
              we need A < B < C and A < C.
            */
            return some_morespecific && cva && ckind == JL_VARARG_BOUND && num_occurs((jl_tvar_t*)jl_unwrap_vararg_num(clast), env) > 1;
        }

        // Tuple{..., T} not more specific than Tuple{..., Vararg{S}} if S is diagonal
        if (!cms && i == clen-1 && clen == plen && !cva && pva && eq_msp(ce, pe, c0, p0, env) &&
            jl_is_typevar(ce) && jl_is_typevar(pe) && !cdiag && pdiag)
            return 0;

        if (cms) some_morespecific = 1;
        i++;
    }
    if (cva && pva && clen > plen && (!pdiag || cdiag))
        return 1;
    if (cva && !pva && !some_morespecific)
        return 0;
    return some_morespecific || (cdiag && !pdiag);
}

static size_t tuple_full_length(jl_value_t *t)
{
    size_t n = jl_nparams(t);
    if (n == 0) return 0;
    jl_value_t *last = jl_unwrap_unionall(jl_tparam(t,n-1));
    if (jl_is_vararg(last)) {
        jl_value_t *N = jl_unwrap_vararg_num(last);
        if (jl_is_long(N))
            n += jl_unbox_long(N)-1;
    }
    return n;
}

// Called when a is a bound-vararg and b is not a vararg. Sets the vararg length
// in a to match b, as long as this makes some earlier argument more specific.
static int args_morespecific_fix1(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, int swap, jl_typeenv_t *env)
{
    size_t n = jl_nparams(a);
    int taillen = tuple_full_length(b)-n+1;
    if (taillen <= 0)
        return -1;
    assert(jl_is_va_tuple((jl_datatype_t*)a));
    jl_datatype_t *new_a = NULL;
    jl_value_t *e[2] = { jl_unwrap_vararg_num(jl_unwrap_unionall(jl_tparam(a, n-1))), jl_box_long(taillen) };
    JL_GC_PUSH2(&new_a, &e[1]);
    // (a type made to be compared, which nobody applies: no membership its bounds ask is asked, compiler §4.8, §5.2)
    int making = jl_set_making_fields(1);
    new_a = (jl_datatype_t*)jl_instantiate_type_with((jl_value_t*)a, e, 1);
    jl_set_making_fields(making);
    int changed = 0;
    for (size_t i = 0; i < n-1; i++) {
        if (jl_tparam(a, i) != jl_tparam(new_a, i)) {
            changed = 1;
            break;
        }
    }
    int ret = -1;
    if (changed) {
        if (eq_msp(b, (jl_value_t*)new_a, b0, a0, env))
            ret = swap;
        else if (swap)
            ret = type_morespecific_(b, (jl_value_t*)new_a, b0, a0, 0, env);
        else
            ret = type_morespecific_((jl_value_t*)new_a, b, a0, b0, 0, env);
    }
    JL_GC_POP();
    return ret;
}

static int count_occurs(jl_value_t *t, jl_tvar_t *v)
{
    if (t == (jl_value_t*)v)
        return 1;
    if (jl_is_uniontype(t)) {
        int a = count_occurs(((jl_uniontype_t*)t)->a, v);
        int b = count_occurs(((jl_uniontype_t*)t)->b, v);
        return a > b ? a : b;
    }
    if (jl_is_unionall(t)) {
        if (((jl_unionall_t*)t)->var == v)
            return 0;
        return count_occurs(((jl_unionall_t*)t)->body, v);
    }
    if (jl_is_vararg(t)) {
        jl_vararg_t *vm = (jl_vararg_t*)t;
        if (vm->T) {
            return count_occurs(vm->T, v) + (vm->N ? count_occurs(vm->N, v) : 0);
        }
    }
    if (jl_is_datatype(t)) {
        int i, c=0;
        for(i=0; i < jl_nparams(t); i++)
            c += count_occurs(jl_tparam(t,i), v);
        return c;
    }
    return 0;
}

static int num_occurs(jl_tvar_t *v, jl_typeenv_t *env)
{
    while (env != NULL) {
        if (env->var == v)
            return (int)(ssize_t)env->val;
        env = env->prev;
    }
    return 0;
}

int tuple_cmp_typeofbottom(jl_datatype_t *a, jl_datatype_t *b)
{
    size_t i, la = jl_nparams(a), lb = jl_nparams(b);
    for (i = 0; i < la || i < lb; i++) {
        jl_value_t *pa = i < la ? jl_tparam(a, i) : NULL;
        jl_value_t *pb = i < lb ? jl_tparam(b, i) : NULL;
        assert(jl_typeofbottom_type); // for clang-sa
        int xa = pa == (jl_value_t*)jl_typeofbottom_type || pa == (jl_value_t*)jl_typeofbottom_type->super;
        int xb = pb == (jl_value_t*)jl_typeofbottom_type || pb == (jl_value_t*)jl_typeofbottom_type->super;
        if (xa != xb)
            return xa - xb;
    }
    return 0;
}


#define HANDLE_UNIONALL_A                                               \
    jl_unionall_t *ua = (jl_unionall_t*)a;                              \
    jl_typeenv_t newenv = { ua->var, 0x0, env };                        \
    newenv.val = (jl_value_t*)(intptr_t)count_occurs(ua->body, ua->var); \
    return type_morespecific_(ua->body, b, a0, b0, invariant, &newenv)

#define HANDLE_UNIONALL_B                                               \
    jl_unionall_t *ub = (jl_unionall_t*)b;                              \
    jl_typeenv_t newenv = { ub->var, 0x0, env };                        \
    newenv.val = (jl_value_t*)(intptr_t)count_occurs(ub->body, ub->var); \
    return type_morespecific_(a, ub->body, a0, b0, invariant, &newenv)

// whether an argument's type is a set, or has one among the parts of its union or intersection
static int has_set_part(jl_value_t *t) JL_NOTSAFEPOINT
{
    while (jl_is_unionall(t) || jl_is_typevar(t))
        t = jl_is_unionall(t) ? ((jl_unionall_t*)t)->body : ((jl_tvar_t*)t)->ub;
    if (jl_is_uniontype(t))
        return has_set_part(((jl_uniontype_t*)t)->a) || has_set_part(((jl_uniontype_t*)t)->b);
    return jl_is_datatype(t) && (((jl_datatype_t*)t)->name->open_set || jl_is_all_type(t));
}

// a at least as specific as b, at an argument where a set occurs (compiler §5.2): a union is as specific as its least
// specific part, an intersection as its most specific one, and a closed type is more specific than a set. The relation is
// transitive, so the order made of it is.
static int parts_cover(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, jl_typeenv_t *env)
{
    if (a == b)
        return 1;
    if (jl_is_typevar(a))
        return parts_cover(((jl_tvar_t*)a)->ub, b, a0, b0, env);
    if (jl_is_typevar(b))
        return parts_cover(a, ((jl_tvar_t*)b)->ub, a0, b0, env);
    if (jl_is_unionall(a) || jl_is_unionall(b)) {
        jl_unionall_t *u = (jl_unionall_t*)(jl_is_unionall(a) ? a : b);
        jl_typeenv_t newenv = { u->var, (jl_value_t*)(intptr_t)count_occurs(u->body, u->var), env };
        return jl_is_unionall(a) ? parts_cover(u->body, b, a0, b0, &newenv) : parts_cover(a, u->body, a0, b0, &newenv);
    }
    if (jl_is_uniontype(a))
        return parts_cover(((jl_uniontype_t*)a)->a, b, a0, b0, env) && parts_cover(((jl_uniontype_t*)a)->b, b, a0, b0, env);
    if (jl_is_all_type(b) && jl_is_datatype(jl_tparam0(b))) {
        jl_value_t *tb = jl_tparam0(b);
        for (size_t i = 0; i < jl_nparams(tb); i++)
            if (!parts_cover(a, jl_tparam(tb, i), a0, b0, env))
                return 0;
        return 1;
    }
    if (jl_is_uniontype(b) &&
            (parts_cover(a, ((jl_uniontype_t*)b)->a, a0, b0, env) || parts_cover(a, ((jl_uniontype_t*)b)->b, a0, b0, env)))
        return 1;
    if (jl_is_all_type(a) && jl_is_datatype(jl_tparam0(a))) {
        jl_value_t *ta = jl_tparam0(a);
        for (size_t i = 0; i < jl_nparams(ta); i++)
            if (parts_cover(jl_tparam(ta, i), b, a0, b0, env))
                return 1;
        return 0;
    }
    return !jl_is_uniontype(b) && (sub_msp(a, b, b0, env) || type_morespecific_(a, b, a0, b0, 0, env));
}

static int type_morespecific_(jl_value_t *a, jl_value_t *b, jl_value_t *a0, jl_value_t *b0, int invariant, jl_typeenv_t *env)
{
    if (a == b)
        return 0;

    if (jl_is_tuple_type(a) && jl_is_tuple_type(b)) {
        // compare whether a and b have Type{Union{}} included,
        // which makes them instantly the most specific, regardless of all else,
        // for whichever is left most (the left-to-right behavior here ensures
        // we do not need to keep track of conflicts with multiple methods).
        int msp = tuple_cmp_typeofbottom((jl_datatype_t*)a, (jl_datatype_t*)b);
        if (msp)
            return msp > 0;
        // When one is JL_VARARG_BOUND and the other has fixed length,
        // allow the argument length to fix the tvar
        jl_vararg_kind_t akind = jl_va_tuple_kind((jl_datatype_t*)a);
        jl_vararg_kind_t bkind = jl_va_tuple_kind((jl_datatype_t*)b);
        int ans = -1;
        if (akind == JL_VARARG_BOUND && bkind < JL_VARARG_BOUND) {
            ans = args_morespecific_fix1(a, b, a0, b0, 0, env);
            if (ans == 1) return 1;
        }
        if (bkind == JL_VARARG_BOUND && akind < JL_VARARG_BOUND) {
            ans = args_morespecific_fix1(b, a, b0, a0, 1, env);
            if (ans == 0) return 0;
        }
        return tuple_morespecific((jl_datatype_t*)a, (jl_datatype_t*)b, a0, b0, invariant, env);
    }

    if (!invariant) {
        if ((jl_datatype_t*)a == jl_any_type) return 0;
        if ((jl_datatype_t*)b == jl_any_type && !jl_is_typevar(a)) return 1;
    }

    if (!invariant && (jl_is_uniontype(a) || jl_is_uniontype(b) || jl_is_all_type(a) || jl_is_all_type(b)) &&
            (has_set_part(a) || has_set_part(b))) {
        if (jl_is_unionall(a)) {
            HANDLE_UNIONALL_A;
        }
        if (jl_is_unionall(b)) {
            HANDLE_UNIONALL_B;
        }
        // of two types that rank the same, the narrower one is more specific: a set before a union that holds it
        return parts_cover(a, b, a0, b0, env) &&
               (!parts_cover(b, a, b0, a0, env) || (sub_msp(a, b, b0, env) && !sub_msp(b, a, a0, env)));
    }

    if (jl_is_uniontype(a)) {
        if (jl_is_unionall(b)) {
            HANDLE_UNIONALL_B;
        }
        // Union a is more specific than b if some element of a is more specific than b, but
        // not vice-versa.
        if (sub_msp(b, a, a0, env))
            return 0;
        jl_uniontype_t *u = (jl_uniontype_t*)a;
        if (type_morespecific_(u->a, b, a0, b0, invariant, env) || type_morespecific_(u->b, b, a0, b0, invariant, env)) {
            if (jl_is_uniontype(b)) {
                jl_uniontype_t *v = (jl_uniontype_t*)b;
                if (type_morespecific_(v->a, a, b0, a0, invariant, env) || type_morespecific_(v->b, a, b0, a0, invariant, env))
                    return 0;
            }
            return 1;
        }
        return 0;
    }

    if (jl_is_type_type(a) && !invariant) {
        if (b == (jl_value_t*)jl_typeofbottom_type)
            return 0;
        jl_value_t *tp0a = jl_tparam0(a);
        if (jl_is_typevar(tp0a)) {
            jl_value_t *ub = ((jl_tvar_t*)tp0a)->ub;
            if (jl_is_kind(b) && !sub_msp((jl_value_t*)jl_any_type, ub, b0, env))
                return 1;
        }
        else if (tp0a == jl_bottom_type) {
            if (sub_msp(b, (jl_value_t*)jl_type_type, (jl_value_t*)jl_type_type, env))
                return 1;
        }
        else if (b == (jl_value_t*)jl_datatype_type || b == (jl_value_t*)jl_unionall_type ||
                 b == (jl_value_t*)jl_uniontype_type) {
            return 1;
        }
    }

    if (jl_is_uniontype(b)) {
        if (jl_is_unionall(a)) {
            HANDLE_UNIONALL_A;
        }
        jl_uniontype_t *u = (jl_uniontype_t*)b;
        if (type_morespecific_(a, u->a, a0, b0, invariant, env) || type_morespecific_(a, u->b, a0, b0, invariant, env))
            return !type_morespecific_(b, a, b0, a0, invariant, env);
        return 0;
    }

    if (jl_is_datatype(a) && jl_is_datatype(b)) {
        jl_datatype_t *tta = (jl_datatype_t*)a, *ttb = (jl_datatype_t*)b;
        // Type{Union{}} is more specific than other types, so TypeofBottom must be too
        if (tta == jl_typeofbottom_type && (jl_is_kind(b) || jl_is_type_type(b)))
            return 1;
        int super = 0;
        while (tta != jl_any_type) {
            if (tta->name == ttb->name) {
                if (super) {
                    if (tta->name != jl_type_typename) return 1;
                    jl_value_t *tp0 = jl_tparam0(b);
                    if (jl_is_typevar(tp0)) {
                        if (sub_msp((jl_value_t*)jl_any_type, ((jl_tvar_t*)tp0)->ub, b0, env))
                            return 1;
                    }
                }
                assert(jl_nparams(tta) == jl_nparams(ttb));
                int ascore=0, bscore=0, ascore1=0, bscore1=0, adiag=0, bdiag=0;
                for(size_t i=0; i < jl_nparams(tta); i++) {
                    jl_value_t *apara = jl_tparam(tta,i);
                    jl_value_t *bpara = jl_tparam(ttb,i);
                    int afree = jl_has_free_typevars(apara);
                    int bfree = jl_has_free_typevars(bpara);
                    if (!afree && !bfree && !jl_types_equal(apara, bpara))
                        return 0;
                    if (type_morespecific_(apara, bpara, a0, b0, 1, env) && (jl_is_typevar(apara) || !afree || bfree))
                        ascore += 1;
                    else if (type_morespecific_(bpara, apara, b0, a0, 1, env) && (jl_is_typevar(bpara) || !bfree || afree))
                        bscore += 1;
                    else if (eq_msp(apara, bpara, a0, b0, env)) {
                        if (!afree && bfree)
                            ascore += 1;
                        else if (afree && !bfree)
                            bscore += 1;
                    }
                    if (jl_is_typevar(bpara) && !jl_is_typevar(apara) && !jl_is_type(apara))
                        ascore1 = 1;
                    else if (jl_is_typevar(apara) && !jl_is_typevar(bpara) && !jl_is_type(bpara))
                        bscore1 = 1;
                    if (!adiag && jl_is_typevar(apara)) {
                        for(int j=i+1; j < jl_nparams(tta); j++) {
                            if (jl_has_typevar(jl_tparam(tta,j), (jl_tvar_t*)apara)) {
                                adiag = 1; break;
                            }
                        }
                    }
                    if (!bdiag && jl_is_typevar(bpara)) {
                        for(int j=i+1; j < jl_nparams(ttb); j++) {
                            if (jl_has_typevar(jl_tparam(ttb,j), (jl_tvar_t*)bpara)) {
                                bdiag = 1; break;
                            }
                        }
                    }
                }
                if (ascore1 > bscore1)
                    return 1;
                if (bscore1 > ascore1 || bscore > ascore || bdiag > adiag)
                    return 0;
                return ascore > bscore || adiag > bdiag;
            }
            tta = tta->super; super = 1;
        }
        if (!invariant) {
            // compiler §5.2: at a position, a closed non-Any typename orders
            // above an open one; open-vs-open goes by the set-in-set entries, else
            // unordered. With no open sets this is two false bit reads. Invariant
            // (container-parameter) positions keep vanilla semantics.
            jl_datatype_t *ua = (jl_datatype_t*)jl_unwrap_unionall(a);
            jl_datatype_t *ub = (jl_datatype_t*)jl_unwrap_unionall(b);
            if (ub->name->open_set && a != (jl_value_t*)jl_any_type && !ua->name->open_set)
                return 1; // closed (non-Any) beats open (compiler §5.2)
            if (ua->name->open_set && ub->name->open_set)
                // a set below another was found by subtyping before this (`parts_cover`): two families of sets are
                // not ordered by their names, `X{Float64}` is under `Y{Float64}` only where an entry says so
                return 0;
        }
        return 0;
    }

    if (jl_is_typevar(a)) {
        if (jl_is_typevar(b)) {
            return (( type_morespecific_((jl_value_t*)((jl_tvar_t*)a)->ub,
                                         (jl_value_t*)((jl_tvar_t*)b)->ub, a0, b0, 0, env) &&
                     !type_morespecific_((jl_value_t*)((jl_tvar_t*)a)->lb,
                                         (jl_value_t*)((jl_tvar_t*)b)->lb, a0, b0, 0, env)) ||
                    ( type_morespecific_((jl_value_t*)((jl_tvar_t*)b)->lb,
                                         (jl_value_t*)((jl_tvar_t*)a)->lb, b0, a0, 0, env) &&
                     !type_morespecific_((jl_value_t*)((jl_tvar_t*)b)->ub,
                                         (jl_value_t*)((jl_tvar_t*)a)->ub, b0, a0, 0, env)));
        }
        if (!jl_is_type(b))
            return 0;
        if (invariant) {
            if (((jl_tvar_t*)a)->ub == jl_bottom_type)
                return 1;
            if (!jl_has_free_typevars(b))
                return 0;
            if (eq_msp(((jl_tvar_t*)a)->ub, b, a0, b0, env))
                return num_occurs((jl_tvar_t*)a, env) >= 2;
        }
        else {
            // need `{T,T} where T` more specific than `{Any, Any}`
            if (b == (jl_value_t*)jl_any_type && ((jl_tvar_t*)a)->ub == (jl_value_t*)jl_any_type &&
                num_occurs((jl_tvar_t*)a, env) >= 2)
                return 1;
        }
        return type_morespecific_(((jl_tvar_t*)a)->ub, b, a0, b0, 0, env);
    }
    if (jl_is_typevar(b)) {
        if (!jl_is_type(a))
            return 1;
        if (invariant) {
            if (((jl_tvar_t*)b)->ub == jl_bottom_type)
                return 0;
            if (jl_has_free_typevars(a)) {
                if (type_morespecific_(a, ((jl_tvar_t*)b)->ub, a0, b0, 0, env))
                    return 1;
                if (eq_msp(a, ((jl_tvar_t*)b)->ub, a0, b0, env))
                    return num_occurs((jl_tvar_t*)b, env) < 2;
                return 0;
            }
            else {
                if (obviously_disjoint(a, ((jl_tvar_t*)b)->ub, 1))
                    return 0;
                if (type_morespecific_(((jl_tvar_t*)b)->ub, a, b0, a0, 0, env))
                    return 0;
                return 1;
            }
        }
        return type_morespecific_(a, ((jl_tvar_t*)b)->ub, a0, b0, 0, env);
    }

    if (jl_is_unionall(a)) {
        HANDLE_UNIONALL_A;
    }
    if (jl_is_unionall(b)) {
        HANDLE_UNIONALL_B;
    }

    return 0;
}

// the order of two signatures in which a set occurs (compiler §5.2), in the query's world and by its supertraits alone
// (MEMBERSHIP_ORDER_BIT), whatever mode the caller asks in
static int sets_morespecific(jl_value_t *a, jl_value_t *b, int subtyping)
{
    int could = set_membership_bit(MEMBERSHIP_COULD_BIT, 0), order = set_membership_bit(MEMBERSHIP_ORDER_BIT, 1);
    int r;
    if (!subtyping)
        r = type_morespecific_(a, b, a, b, 0, NULL);
    else if (jl_subtype(b, a)) // two signatures equal through a supertrait: the one narrower as declared
        r = jl_subtype(a, b) && jl_subtype_declared(a, b) && !jl_subtype_declared(b, a);
    else if (jl_subtype(a, b))
        r = 1;
    else {
        // as wholes, with a closed type under every set: the comparison by arguments misses this where variables bound
        // one another
        set_membership_bit(MEMBERSHIP_COULD_BIT, 1);
        int under = jl_subtype(a, b), over = jl_subtype(b, a);
        set_membership_bit(MEMBERSHIP_COULD_BIT, 0);
        r = under != over ? under : type_morespecific_(a, b, a, b, 0, NULL);
    }
    set_membership_bit(MEMBERSHIP_ORDER_BIT, order);
    set_membership_bit(MEMBERSHIP_COULD_BIT, could);
    return r;
}

JL_DLLEXPORT int jl_type_morespecific(jl_value_t *a, jl_value_t *b)
{
    int sets = jl_has_open_set_in(a) || jl_has_open_set_in(b);
    // (a closed type and a set are disjoint by their chains and ordered all the same)
    if (!sets && obviously_disjoint(a, b, 1))
        return 0;
    if (jl_has_free_typevars(a) || jl_has_free_typevars(b))
        return 0;
    if (sets)
        return sets_morespecific(a, b, 1);
    if (jl_subtype(b, a))
        return 0;
    if (jl_subtype(a, b))
        return 1;
    return type_morespecific_(a, b, a, b, 0, NULL);
}

JL_DLLEXPORT int jl_type_morespecific_no_subtype(jl_value_t *a, jl_value_t *b)
{
    if (jl_has_open_set_in(a) || jl_has_open_set_in(b))
        return sets_morespecific(a, b, 0);
    return type_morespecific_(a, b, a, b, 0, NULL);
}

// Equivalent to `jl_type_morespecific` of the signatures, except that more recent
// methods are more specific, iff the methods signatures are type-equal
JL_DLLEXPORT int jl_method_morespecific(jl_method_t *ma, jl_method_t *mb)
{
    jl_value_t *a = (jl_value_t*)ma->sig;
    jl_value_t *b = (jl_value_t*)mb->sig;
    if (jl_has_open_set_in(a) || jl_has_open_set_in(b)) {
        if (jl_types_equal(a, b))
            return jl_atomic_load_relaxed(&ma->primary_world) > jl_atomic_load_relaxed(&mb->primary_world);
        return jl_type_morespecific(a, b);
    }
    if (obviously_disjoint(a, b, 1))
        return 0;
    if (jl_has_free_typevars(a) || jl_has_free_typevars(b))
        return 0;
    if (jl_subtype(b, a)) {
        if (jl_types_equal(a, b))
            return jl_atomic_load_relaxed(&ma->primary_world) > jl_atomic_load_relaxed(&mb->primary_world);
        return 0;
    }
    if (jl_subtype(a, b))
        return 1;
    return type_morespecific_(a, b, a, b, 0, NULL);
}

#ifdef __cplusplus
}
#endif
