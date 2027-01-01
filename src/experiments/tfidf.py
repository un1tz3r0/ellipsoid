import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
fit=[p for p in open('/home/claude/data/train.txt').read().lower().split('\n\n')]
for name in('news','wiki'):
    L=open(f'/home/claude/work/{name}.crops',errors='replace').read().split('\n')[:-1]; n=len(L)//2
    for kw,lab in(({'token_pattern':r'\w+'},'word'),({'analyzer':'char_wb','ngram_range':(3,5),'max_features':300000},'char3-5')):
        v=TfidfVectorizer(sublinear_tf=True,**kw).fit(fit[:60000]+fit[-14000:]); S=(v.transform(L[:n])@v.transform(L[n:]).T).toarray(); S=S+1e-9*np.random.rand(*S.shape)
        r=(S>np.diag(S)[:,None]).sum(1); print(name,lab,'R@1 %.1f R@10 %.1f'%(100*(r<1).mean(),100*(r<10).mean()))
