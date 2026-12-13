#ifdef COORDS_FACTORED
// probed direction of node (RS = omega node, DI = eta node [x ring]) as R[RS] d[DI] (rotation i*3+j: v_j = sum_i R_ij d_i)
#define COORD_F(cp, RS, DI, vx, vy, vz) { __global const float *Rm_ = (cp) + COORDS_ROT_OFF + (long)(RS) * 9; \
    __global const float *d_ = (cp) + (long)(DI) * 3; \
    vx = Rm_[0] * d_[0] + Rm_[3] * d_[1] + Rm_[6] * d_[2]; \
    vy = Rm_[1] * d_[0] + Rm_[4] * d_[1] + Rm_[7] * d_[2]; \
    vz = Rm_[2] * d_[0] + Rm_[5] * d_[1] + Rm_[8] * d_[2]; }
#endif
