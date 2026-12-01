"""Policy network π(a_t | S_t) = A* · W_c · ReLU(W_d [h_t; q_t; g_{e_t}])   (paper Eq. 4-6, 11).

- q encoded once by a (frozen or lightly tuned) Transformer encoder; per-step projection q^(t)
- q_t: attention over question tokens conditioned on each candidate relation r*
- h_t: LSTM over previously taken relations
- g_{e_t}: LEGAT node state (zeros when use_legat=False, for the ablation)
"""
