# Count-constrained variance certificates (round 3)
Author-review research package, not a submitted or accepted paper.
Run from round3 after installing requirements.txt:
    python fetch_pinned.py
    python test_count_cert.py
    python test_rb.py
    sha256sum -c results/frozen_round3.sha256
    for i in 0 1 2 3; do
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_round3.py --panel new --seeds 10 --start 810 --parts 4 --part "$i" --out "confirm_$i.csv"
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python old_cert_control.py --panel new --seeds 10 --start 810 --parts 4 --part "$i" --out "old_$i.csv"
    done
    python summarize.py
    python swap_rb.py
    python swap_rb_source.py
    python make_paper.py
Compile paper/main.tex twice with XeLaTeX, elsarticle, Latin Modern Roman/Math and included vector figures. Supplementary local averaging is post-lock and not part of the primary Holm tests; each target hash, logged original sample allocation and point estimate is reconstructed. Only recorded audited labels enter compatible-path enumeration.
Data files are not redistributed. Pinned manifest specifies original public UCI URLs and SHA256 hashes. Only 11 datasets required for confirmation. Root run_design.py, additional.py and round2/bounded.py are historical dependencies. Prior strict control is v4 with binary-dataset and output adapters. Round3 primary preserves the original point design and ensemble reference. pilot_dev.csv and count_cert_v1.py are development records, not the frozen final method. Audit IDs are row indices of retained public frames; remaining labels enter only retrospective evaluation. Python 3.12.16. Conditional variance and unconditional Rao–Blackwell results differ; neither implies exact interval coverage.
Public repository and author confirmations remain outstanding.
