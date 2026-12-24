#ifndef ACE_RUNTIME_PHASE_H
#define ACE_RUNTIME_PHASE_H

/* P7 automatic policy, shared by the calibration guest and the real queue.
 * pos counts committed prompt rows BEFORE this chunk. A group is one
 * independent Decode micro-batch, not one lane or one generated token. */
static inline int ace_phase_eligible(unsigned pos, unsigned groups) {
    return groups && pos >= 128u && (groups <= 2u || pos >= 448u);
}

#endif
