import subprocess,json,glob,os,re,collections,sys,time
voc=collections.Counter(re.findall(r"[a-z]+",open('work/corpora/mixed-tiny-wiki/train.txt',encoding='utf-8',errors='replace').read().lower()))
ok={w for w,c in voc.items() if c>=3}
P={'story':"Once upon a time, there was a little girl named Lily. She loved to play outside in the garden with her dog. One day, Lily and her dog went to the park. They saw a big tree and a small bird. The bird was sad because it could not find its mother. Lily wanted to help the bird, so she ",
'wiki':"The city is located on the northern bank of the river and was founded in the early 12th century . During the war the town was heavily damaged , and most of the old buildings were rebuilt in the following years . The population of the city in 2010 was "}
runs=sorted(glob.glob('work/core-runs/honey-q*-20261128'))
out={}
for d in runs:
    n=os.path.basename(d); tot=collections.Counter(); samples=[]
    t=time.time()
    for name,p in P.items():
        for seed in range(1,6):
            r=subprocess.run([d+'/bin/hexweave.exe','complete','--config','work/core-runs/'+n+'.json','--checkpoint','a000000131072','--prompt',p,'--max-new-bytes','200','--top-p','0.9','--temperature','0.8','--seed',str(seed)],capture_output=True,text=True,encoding='utf-8',errors='replace')
            j=json.loads(r.stdout); txt=j.get('completion') or j.get('text') or j.get('generated')
            ws=re.findall(r"[a-z]+",txt.lower())[1:-1]
            tot['w']+=len(ws); tot['real']+=sum(w in ok for w in ws)
            L=[w for w in ws if len(w)>=4]; tot['L']+=len(L); tot['Lreal']+=sum(w in ok for w in L)
            tot[name+'_digits']+=sum(ch.isdigit() for ch in txt)
            tot['dbl']+=len(re.findall(r"(.)\1\1",txt))
            if seed==1: samples.append((name,txt))
    print(n[:22],'words',tot['w'],'real %.1f%%'%(100*tot['real']/tot['w']),'| 4+letters',tot['L'],'real %.1f%%'%(100*tot['Lreal']/max(1,tot['L'])),'| triple-letters',tot['dbl'],'| digits story/wiki',tot['story_digits'],tot['wiki_digits'],'| %.0fs'%(time.time()-t),flush=True)
