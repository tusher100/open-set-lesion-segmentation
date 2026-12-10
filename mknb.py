import json,re,sys
src=open(sys.argv[1]).read(); out=sys.argv[2]
cells=[]
for chunk in re.split(r'^# %%', src, flags=re.M)[1:]:
    head,_,body=chunk.partition('\n')
    if head.strip()=='[markdown]':
        lines=[l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.strip('\n').split('\n')]
        cells.append(dict(cell_type='markdown',metadata={},source='\n'.join(lines)))
    else:
        b=body.strip('\n')
        if b.strip().startswith('#WRITEFILE'):
            f=b.strip().split()[1]; b=f'%%writefile /kaggle/working/{f}\n'+open(f).read().rstrip('\n')
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=b))
json.dump(dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),nbformat=4,nbformat_minor=5),open(out,'w'),indent=1)
print(out,len(cells))
