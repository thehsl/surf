#!/usr/bin/env bash
set -euo pipefail

ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"

mkdir -p "$ROOT"/{data/splits,logs,pbs,results/{human,arabidopsis,rice,flm},.uv_cache,.tmp}

if [ ! -x "$ROOT/time" ]; then
  cp -f /usr/bin/time "$ROOT/time"
  chmod +x "$ROOT/time"
fi

export PATH="/home/hyunsu.lim/.cargo/bin:$PATH"
cargo build --release --manifest-path "$ROOT/surf/Cargo.toml"

PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
"$PY_EVAL" "$ROOT/scripts/split_genomes.py"

cat > "$ROOT/pbs/01a_hs_surf_21_no21.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_01a_hs1
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=72:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_01a_hs1.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/human" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/human"
SPL="$ROOT/data/splits"
C21_FA="$SPL/human_chr21.fasta"
C21_GFF="$SPL/human_chr21.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C21_GFF" -q "$bed" -f "$C21_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C21_GFF" -q "$bed" -f "$C21_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/surf_chr21_train.time.txt" "$SURF" --train "$C21_FA" -g "$C21_GFF" -o "$RES/surf_chr21.model"
"$TIME_BIN" -v -o "$RES/surf_chr21_self.time.txt" "$SURF" "$C21_FA" --model "$RES/surf_chr21.model" -o "$RES/surf_chr21_self.bed"
eval_both "surf_chr21_self" "$RES/surf_chr21_self.bed"

"$TIME_BIN" -v -o "$RES/surf_no21_train.time.txt" "$SURF" --train "$SPL/human_no21.fasta" -g "$SPL/human_no21.gff3" -o "$RES/surf_no21.model"
"$TIME_BIN" -v -o "$RES/surf_no21_pred21.time.txt" "$SURF" "$C21_FA" --model "$RES/surf_no21.model" -o "$RES/surf_no21_pred21.bed"
eval_both "surf_no21_pred21" "$RES/surf_no21_pred21.bed"
echo "DONE 01a_hs_surf_21_no21"
PBSEOF

cat > "$ROOT/pbs/01b_hs_surf_all.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_01b_hsall
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=72:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_01b_hsall.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/human" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/human"
SPL="$ROOT/data/splits"
HS_FA="$ROOT/data/human.t2t-chm13v2.0.fasta.gz"
HS_GFF="$ROOT/data/human.t2t-chm13v2.0.gff3.gz"
C21_FA="$SPL/human_chr21.fasta"
C21_GFF="$SPL/human_chr21.gff3"

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$HS_FA" -g "$HS_GFF" -o "$RES/surf_all.model"
"$TIME_BIN" -v -o "$RES/surf_all_pred21.time.txt" "$SURF" "$C21_FA" --model "$RES/surf_all.model" -o "$RES/surf_all_pred21.bed"
"$PY_EVAL" "$ACC" -r "$C21_GFF" -q "$RES/surf_all_pred21.bed" -f "$C21_FA" --format json > "$RES/surf_all_pred21.acc.json"
"$PY_EVAL" "$IG" -r "$C21_GFF" -q "$RES/surf_all_pred21.bed" -f "$C21_FA" > "$RES/surf_all_pred21.ig.acc.json"
echo "DONE 01b_hs_surf_all"
PBSEOF

cat > "$ROOT/pbs/01c_hs_competitors.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_01c_hscomp
#PBS -q workq
#PBS -l select=1:ncpus=80:mem=128gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_01c_hscomp.log

set -euo pipefail
export PATH="/home/hyunsu.lim/.local/bin:$PATH"
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export UV_CACHE_DIR="$ROOT/.uv_cache"
export TMPDIR="$ROOT/.tmp"
mkdir -p "$TMPDIR" "$ROOT/results/human" "$ROOT/logs"
TIME_BIN="$ROOT/time"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
PY_SAI="/data1/HS/micromamba/envs/spliceai/bin/python"
PY_SM="/data1/HS/micromamba/envs/smsplice/bin/python"
RES="$ROOT/results/human"
SPL="$ROOT/data/splits"
C21_FA="$SPL/human_chr21.fasta"
C21_GFF="$SPL/human_chr21.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C21_GFF" -q "$bed" -f "$C21_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C21_GFF" -q "$bed" -f "$C21_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/alphagenome1.time.txt" \
  uv run --python 3.12 --with "alphagenome>=2.1.0" --with python-dotenv python3 "$ROOT/scripts/bench_alphagenome_wg.py" \
    --version v1 --fasta "$C21_FA" --bed "$RES/alphagenome1.bed" --meta "$RES/alphagenome1.meta.json" --threshold 0.5
eval_both "alphagenome1" "$RES/alphagenome1.bed"

"$TIME_BIN" -v -o "$RES/alphagenome2.time.txt" \
  uv run --python 3.12 --with "alphagenome>=2.1.0" --with python-dotenv python3 "$ROOT/scripts/bench_alphagenome_wg.py" \
    --version v2 --fasta "$C21_FA" --bed "$RES/alphagenome2.bed" --meta "$RES/alphagenome2.meta.json" --threshold 0.5
eval_both "alphagenome2" "$RES/alphagenome2.bed"

"$TIME_BIN" -v -o "$RES/smsplice.time.txt" \
  "$PY_SM" "$ROOT/scripts/bench_smsplice_wg.py" \
    --organism human --fasta "$C21_FA" --bed "$RES/smsplice.bed" --meta "$RES/smsplice.meta.json" --threads 80
eval_both "smsplice" "$RES/smsplice.bed"

"$TIME_BIN" -v -o "$RES/spliceai1.time.txt" \
  "$PY_SAI" "$ROOT/scripts/bench_spliceai1_wg.py" \
    --fasta "$C21_FA" --bed "$RES/spliceai1.bed" --meta "$RES/spliceai1.meta.json" --threads 80 --batch 64 --threshold 0.5
eval_both "spliceai1" "$RES/spliceai1.bed"

MDIR="$ROOT/models/spliceai2"
"$TIME_BIN" -v -o "$RES/spliceai2.time.txt" \
  uv run --python 3.12 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --with spliceai2 python3 "$ROOT/scripts/bench_spliceai2_wg.py" \
    --fasta "$C21_FA" \
    --model-dirs "$MDIR/spliceai2_multispecies_13M_01" "$MDIR/spliceai2_multispecies_13M_02" \
    --bed "$RES/spliceai2.bed" --meta "$RES/spliceai2.meta.json" --threads 80 --threshold 0.5
eval_both "spliceai2" "$RES/spliceai2.bed"
echo "DONE 01c_hs_competitors"
PBSEOF

cat > "$ROOT/pbs/02a_at_surf.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_02a_atsurf
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_02a_atsurf.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/arabidopsis" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/arabidopsis"
SPL="$ROOT/data/splits"
AT_FA="$ROOT/data/arabidopsis.col-cc.fasta.gz"
AT_GFF="$ROOT/data/arabidopsis.col-cc.gff3.gz"
C5_FA="$SPL/arabidopsis_chr5.fasta"
C5_GFF="$SPL/arabidopsis_chr5.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C5_GFF" -q "$bed" -f "$C5_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C5_GFF" -q "$bed" -f "$C5_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/surf_chr5_train.time.txt" "$SURF" --train "$C5_FA" -g "$C5_GFF" -o "$RES/surf_chr5.model"
"$TIME_BIN" -v -o "$RES/surf_chr5_self.time.txt" "$SURF" "$C5_FA" --model "$RES/surf_chr5.model" -o "$RES/surf_chr5_self.bed"
eval_both "surf_chr5_self" "$RES/surf_chr5_self.bed"

"$TIME_BIN" -v -o "$RES/surf_no5_train.time.txt" "$SURF" --train "$SPL/arabidopsis_no5.fasta" -g "$SPL/arabidopsis_no5.gff3" -o "$RES/surf_no5.model"
"$TIME_BIN" -v -o "$RES/surf_no5_pred5.time.txt" "$SURF" "$C5_FA" --model "$RES/surf_no5.model" -o "$RES/surf_no5_pred5.bed"
eval_both "surf_no5_pred5" "$RES/surf_no5_pred5.bed"

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$AT_FA" -g "$AT_GFF" -o "$RES/surf_all.model"
"$TIME_BIN" -v -o "$RES/surf_all_pred5.time.txt" "$SURF" "$C5_FA" --model "$RES/surf_all.model" -o "$RES/surf_all_pred5.bed"
eval_both "surf_all_pred5" "$RES/surf_all_pred5.bed"
echo "DONE 02a_at_surf"
PBSEOF

cat > "$ROOT/pbs/02b_at_competitors.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_02b_atcomp
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=64gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_02b_atcomp.log

set -euo pipefail
export PATH="/home/hyunsu.lim/.local/bin:$PATH"
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export UV_CACHE_DIR="$ROOT/.uv_cache"
export TMPDIR="$ROOT/.tmp"
mkdir -p "$TMPDIR" "$ROOT/results/arabidopsis" "$ROOT/logs"
TIME_BIN="$ROOT/time"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
PY_SM="/data1/HS/micromamba/envs/smsplice/bin/python"
RES="$ROOT/results/arabidopsis"
SPL="$ROOT/data/splits"
C5_FA="$SPL/arabidopsis_chr5.fasta"
C5_GFF="$SPL/arabidopsis_chr5.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C5_GFF" -q "$bed" -f "$C5_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C5_GFF" -q "$bed" -f "$C5_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/smsplice.time.txt" \
  "$PY_SM" "$ROOT/scripts/bench_smsplice_wg.py" \
    --organism arabidopsis --fasta "$C5_FA" --bed "$RES/smsplice.bed" --meta "$RES/smsplice.meta.json" --threads 64
eval_both "smsplice" "$RES/smsplice.bed"

"$TIME_BIN" -v -o "$RES/openspliceai.time.txt" \
  uv run --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --with torch --with numpy python3 "$ROOT/scripts/bench_openspliceai_wg.py" \
    --fasta "$C5_FA" --model-dir "$ROOT/models/openspliceai_at_10k" \
    --bed "$RES/openspliceai.bed" --meta "$RES/openspliceai.meta.json" --threads 64 --batch 64 --threshold 0.5
eval_both "openspliceai" "$RES/openspliceai.bed"
echo "DONE 02b_at_competitors"
PBSEOF

cat > "$ROOT/pbs/03a_os_surf_12_no12.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03a_os1
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03a_os1.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$bed" -f "$C12_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C12_GFF" -q "$bed" -f "$C12_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/surf_chr12_train.time.txt" "$SURF" --train "$C12_FA" -g "$C12_GFF" -o "$RES/surf_chr12.model"
"$TIME_BIN" -v -o "$RES/surf_chr12_self.time.txt" "$SURF" "$C12_FA" --model "$RES/surf_chr12.model" -o "$RES/surf_chr12_self.bed"
eval_both "surf_chr12_self" "$RES/surf_chr12_self.bed"

"$TIME_BIN" -v -o "$RES/surf_no12_train.time.txt" "$SURF" --train "$SPL/rice_no12.fasta" -g "$SPL/rice_no12.gff3" -o "$RES/surf_no12.model"
"$TIME_BIN" -v -o "$RES/surf_no12_pred12.time.txt" "$SURF" "$C12_FA" --model "$RES/surf_no12.model" -o "$RES/surf_no12_pred12.bed"
eval_both "surf_no12_pred12" "$RES/surf_no12_pred12.bed"
echo "DONE 03a_os_surf_12_no12"
PBSEOF

cat > "$ROOT/pbs/03b_os_surf_all.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03b_osall
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03b_osall.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
OS_FA="$ROOT/data/rice.agis1.0.fasta.gz"
OS_GFF="$ROOT/data/rice.agis1.0.gff3.gz"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

"$TIME_BIN" -v -o "$RES/surf_all_train.time.txt" "$SURF" --train "$OS_FA" -g "$OS_GFF" -o "$RES/surf_all.model"
"$TIME_BIN" -v -o "$RES/surf_all_pred12.time.txt" "$SURF" "$C12_FA" --model "$RES/surf_all.model" -o "$RES/surf_all_pred12.bed"
"$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$RES/surf_all_pred12.bed" -f "$C12_FA" --format json > "$RES/surf_all_pred12.acc.json"
"$PY_EVAL" "$IG" -r "$C12_GFF" -q "$RES/surf_all_pred12.bed" -f "$C12_FA" > "$RES/surf_all_pred12.ig.acc.json"
echo "DONE 03b_os_surf_all"
PBSEOF

cat > "$ROOT/pbs/03c_os_competitors.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_03c_oscomp
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=64gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_03c_oscomp.log

set -euo pipefail
export PATH="/home/hyunsu.lim/.local/bin:$PATH"
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export UV_CACHE_DIR="$ROOT/.uv_cache"
export TMPDIR="$ROOT/.tmp"
mkdir -p "$TMPDIR" "$ROOT/results/rice" "$ROOT/logs"
TIME_BIN="$ROOT/time"
ACC="$ROOT/surf/scripts/accuracy.py"
IG="$ROOT/scripts/eval_ig.py"
PY_EVAL="/data1/HS/micromamba/envs/edta/bin/python"
PY_SM="/data1/HS/micromamba/envs/smsplice/bin/python"
RES="$ROOT/results/rice"
SPL="$ROOT/data/splits"
C12_FA="$SPL/rice_chr12.fasta"
C12_GFF="$SPL/rice_chr12.gff3"

eval_both() {
  local name="$1" bed="$2"
  "$PY_EVAL" "$ACC" -r "$C12_GFF" -q "$bed" -f "$C12_FA" --format json > "$RES/${name}.acc.json"
  "$PY_EVAL" "$IG" -r "$C12_GFF" -q "$bed" -f "$C12_FA" > "$RES/${name}.ig.acc.json"
}

"$TIME_BIN" -v -o "$RES/smsplice.time.txt" \
  "$PY_SM" "$ROOT/scripts/bench_smsplice_wg.py" \
    --organism arabidopsis --fasta "$C12_FA" --bed "$RES/smsplice.bed" --meta "$RES/smsplice.meta.json" --threads 64
eval_both "smsplice" "$RES/smsplice.bed"

"$TIME_BIN" -v -o "$RES/openspliceai.time.txt" \
  uv run --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --with torch --with numpy python3 "$ROOT/scripts/bench_openspliceai_wg.py" \
    --fasta "$C12_FA" --model-dir "$ROOT/models/openspliceai_at_10k" \
    --bed "$RES/openspliceai.bed" --meta "$RES/openspliceai.meta.json" --threads 64 --batch 64 --threshold 0.5
eval_both "openspliceai" "$RES/openspliceai.bed"
echo "DONE 03c_os_competitors"
PBSEOF

cat > "$ROOT/pbs/04_at_rep_flm.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_04_flm
#PBS -q workq
#PBS -l select=1:ncpus=64:mem=48gb
#PBS -l walltime=06:00:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_04_flm.log

set -euo pipefail
ROOT="/data1/HS/261227-surf-figure3-bench"
cd "$ROOT"
export TMPDIR="$ROOT/.tmp"
export RAYON_NUM_THREADS=64
mkdir -p "$TMPDIR" "$ROOT/results/flm" "$ROOT/logs"
TIME_BIN="$ROOT/time"
SURF="$ROOT/surf/target/release/surf"
RES="$ROOT/results/flm"
AT_FA="$ROOT/data/arabidopsis.col-cc.fasta.gz"
REP_GFF="$ROOT/data/splits/arabidopsis_rep.gff3"

"$TIME_BIN" -v -o "$RES/surf_at_rep_train.time.txt" "$SURF" --train "$AT_FA" -g "$REP_GFF" -o "$RES/surf_at_rep.model"
"$TIME_BIN" -v -o "$RES/surf_at_rep_pred.time.txt" "$SURF" "$AT_FA" --model "$RES/surf_at_rep.model" -o "$RES/surf_at_rep_pred.bed"
awk '$1=="OZ408683.1" && $6=="+" && $2>=31155900 && $2<=31160700' "$RES/surf_at_rep_pred.bed" > "$RES/flm_surf_rep.bed"
echo "DONE 04_at_rep_flm"
PBSEOF

cat > "$ROOT/pbs/05_summarize.pbs" <<"PBSEOF"
#!/usr/bin/env bash
#PBS -N f3_05_summary
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o /data1/HS/261227-surf-figure3-bench/logs/f3_05_summary.log

set -euo pipefail
cd /data1/HS/261227-surf-figure3-bench
/data1/HS/micromamba/envs/edta/bin/python /data1/HS/261227-surf-figure3-bench/scripts/summarize_bench.py
PBSEOF

chmod +x "$ROOT/pbs/"*.pbs

cd "$ROOT"
JIDS=()
for pbs in pbs/02a_at_surf.pbs pbs/04_at_rep_flm.pbs pbs/03a_os_surf_12_no12.pbs pbs/03b_os_surf_all.pbs pbs/01a_hs_surf_21_no21.pbs pbs/01b_hs_surf_all.pbs pbs/01c_hs_competitors.pbs pbs/02b_at_competitors.pbs pbs/03c_os_competitors.pbs; do
  jid=$(qsub "$pbs")
  JIDS+=("$jid")
  echo "Submitted $pbs -> $jid"
done
DEPS=$(IFS=:; echo "${JIDS[*]}")
sum_jid=$(qsub -W "depend=afterok:$DEPS" pbs/05_summarize.pbs)
echo "Submitted pbs/05_summarize.pbs -> $sum_jid (afterok:$DEPS)"
