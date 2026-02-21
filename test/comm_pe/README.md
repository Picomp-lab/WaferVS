# comm_pe

Minimal 2‑PE cross‑PE send/recv example for WSE3 fabric routing.

Files:
- `layout.csl`: 2x1 layout and route config
- `pe_program.csl`: sender/receiver tasks using `fabout_dsd`/`fabin_dsd`

Expected simprint output:
- sender prints start/done
- receiver prints received 4 floats

To integrate with your existing build/run flow, point your CSL compile at
`test/comm_pe/layout.csl` and run the resulting artifact. The receiver buffer
is exported as `recv_buf`.
