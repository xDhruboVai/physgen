import lzma,time,os,glob
src=sorted(glob.glob('datasets/m2/shards/train/*.tar'))[3]
sz=os.path.getsize(src);print(os.path.basename(src),round(sz/1e6),'MB',flush=True)
data=open(src,'rb').read()
for name,f in [('p4 d64M',[{"id":lzma.FILTER_LZMA2,"preset":4,"dict_size":1<<26}]),
               ('p9 d256M',[{"id":lzma.FILTER_LZMA2,"preset":9,"dict_size":1<<28}]),
               ('p9e d256M',[{"id":lzma.FILTER_LZMA2,"preset":9|lzma.PRESET_EXTREME,"dict_size":1<<28}])]:
    t=time.time(); c=lzma.compress(data,format=lzma.FORMAT_XZ,filters=f)
    print(f"{name}: {len(c)/sz:.1%} in {time.time()-t:.0f}s",flush=True)
