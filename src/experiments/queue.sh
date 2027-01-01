while pgrep -x main_run >/dev/null; do sleep 3; done
for seed in 1 2; do for a in 0 1 2; do echo "== abl $a seed $seed"; ABL=$a ./exp train ../data/train.txt f$a.$seed.bin --layers 0 --steps 3000 --report 1000 --seed $seed | tail -1
for c in news wiki; do echo "$c"; ABL=$a ./exp eval ../data/heldout_$c.txt f$a.$seed.bin | grep -E "overlap|calibration error"; done; done; done; echo ALLDONE
