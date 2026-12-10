import sys,glob,os,pandas as pd,numpy as np
d=sys.argv[1]; ref=None
for f in sorted(glob.glob(os.path.join(d,'*.csv'))):
    df=pd.read_csv(f,sep=';',encoding='utf-8-sig')
    df['Séance']=pd.to_datetime(df['Séance'],dayfirst=True); df=df.sort_values('Séance')
    df['Dernier Cours']=pd.to_numeric(df['Dernier Cours'],errors='coerce'); nt=int(df['Dernier Cours'].isna().sum()); df['Dernier Cours']=df['Dernier Cours'].ffill()
    if nt: print('   séances sans cotation:', nt)
    tk=os.path.basename(f)[:-4]; inst=df['Instrument'].iloc[0]
    r=np.log(df['Dernier Cours']).diff().dropna()
    z=(df['Titres Échangés']==0).sum()
    s=set(df['Séance'])
    if ref is None: ref=s
    print(f"{tk:4s} {inst:28s} n={len(df)} {df['Séance'].min().date()}->{df['Séance'].max().date()} NA={int(df.isna().sum().sum())} dup={df['Séance'].duplicated().sum()} vol0={z} "
          f"prix {df['Dernier Cours'].min():.1f}-{df['Dernier Cours'].max():.1f} ret sd={r.std():.4f} min={r.min():.3f} max={r.max():.3f} | absents/ATW={len(ref-s)} en_plus={len(s-ref)}")
    big=r[r.abs()>0.09]
    if len(big): print('   gros mouvements:', [(df.loc[i,'Séance'].date(), round(v,3)) for i,v in big.items()])
