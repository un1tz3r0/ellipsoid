go(){ b=k.$1.$2.$3.bin; echo "#### $1 layers $2 steps $3"; ../work/diagonal train $1.tsv $b --layers $2 --steps $3 --report 1000; echo "== on the 20k test items"; ../work/diagonal eval wiki20k.tsv $b; }
go wiki80k 0 48000; go wiki20k 1 12000; echo ALLDONE
