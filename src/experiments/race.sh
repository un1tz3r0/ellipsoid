go(){ b=/tmp/r.$1.$4.$3.bin; echo "#### $1 $4 seed $3"; ../work/$4 train $1.tsv $b --layers 0 --steps $2 --report 1000 --seed $3 | tail -3; ../work/$4 eval $1.tsv $b; }
for s in 1 2 3; do for m in ellipsoid diagonal point; do go wiki20k 8000 $s $m; go coupled 3000 $s $m; done; done
for s in 1 2; do for m in ellipsoid diagonal; do go independent 1500 $s $m; done; done
echo ALLDONE
