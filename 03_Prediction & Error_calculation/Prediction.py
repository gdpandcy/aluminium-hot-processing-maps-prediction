import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import mimetypes
mimetypes.MimeTypes.read_windows_registry=lambda *a,**k:None
import io,json,pickle,hashlib,threading,queue,traceback,re
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from scipy.interpolate import griddata
from sklearn.metrics import r2_score
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from PIL import Image,ImageTk

PARAMS=['Q','α','n','lnA']
BOUNDS={'Q':(85.,500.),'α':(.001,.1),'n':(2.,12.),'lnA':(10.,70.)}
ELEMENTS=['Zn','Mg','Cu','Fe','Si','Zr','Cr','Ti','V','Mn','Ni','Sc','Ca','Li','Ag','Er']
FEATURES_PROCESS=['Temperature_range','Temperature_mid','Strain_Rate_lg_range','Strain_Rate_lg_mid','Strain']
STYLE={'font.family':'Times New Roman','mathtext.fontset':'stix','axes.unicode_minus':False,
       'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':1.,'axes.grid':False}
SOURCES=[]

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def track(p):
    p=Path(p);SOURCES.append({'path':str(p),'sha256':digest(p)});return p

def read_csv(p):
    p=track(p)
    for enc in ('utf-8-sig','gb18030'):
        try:return pd.read_csv(p,encoding=enc)
        except UnicodeDecodeError:pass
    raise ValueError(f'无法读取CSV：{p}')

class AlloyPredictor:
    def __init__(self,model_dir):
        self.model_dir=Path(model_dir)
        def load(name):
            with open(track(self.model_dir/name),'rb') as f:return pickle.load(f)
        self.features=load('feature_columns_unified.pkl')
        self.scaler_X=load('scaler_X_unified.pkl')
        self.transform=load('transform_info_unified.pkl')
        self.models={};self.scalers={};self.clip_records=[]
        if len(self.features)!=21:raise ValueError(f'预期21个输入特征，实际{len(self.features)}：{self.features}')
        if self.scaler_X.n_features_in_!=len(self.features):raise ValueError('特征清单与标准化器维数不一致')
        for p,name in [('Q','Q'),('α','α'),('n','n'),('lnA','Ln(A)')]:
            self.models[p]=load(f'xgb_model_{name}_unified.pkl')
            self.scalers[p]=load(f'scaler_y_{name}_unified.pkl')
            if self.models[p].get_booster().num_features()!=len(self.features):raise ValueError(f'{p}模型维数不一致')
            self.models[p].set_params(n_jobs=1,device='cpu')

    def inputs(self,alloy,strains):
        eps=np.asarray(strains,dtype=float)
        data={k:np.full(len(eps),alloy['composition'].get(k,0.)) for k in self.features if k not in FEATURES_PROCESS}
        t0,t1=alloy['T'];l0,l1=np.log10(alloy['rate'])
        data.update(Temperature_range=np.full(len(eps),t1-t0),Temperature_mid=np.full(len(eps),(t0+t1)/2),
                    Strain_Rate_lg_range=np.full(len(eps),l1-l0),Strain_Rate_lg_mid=np.full(len(eps),(l0+l1)/2),Strain=eps)
        return pd.DataFrame(data)[self.features]

    def predict(self,alloy,strains):
        inp=self.inputs(alloy,strains)
        X=self.scaler_X.transform(inp.to_numpy())
        result={'ε':np.asarray(strains,dtype=float)}
        for p in PARAMS:
            yp=self.models[p].predict(X)
            v=self.scalers[p].inverse_transform(yp.reshape(-1,1)).ravel()
            key='LNA' if p=='lnA' else p
            if p in ('Q','α'):
                v=np.expm1(v)-self.transform.get(key+'_offset',0.)
            elif p=='n':
                if self.transform.get('n_boxcox',False):
                    lam=self.transform['n_lambda']
                    if lam==0:v=np.exp(v)
                    else:
                        base=lam*v+1
                        if np.any(base<=0):raise ValueError('n的Box-Cox反变换定义域错误，禁止替换为默认值')
                        v=base**(1/lam)
                elif self.transform.get('n_log',False):v=np.expm1(v)
                v=v-self.transform.get('n_offset',0.)
            if not np.isfinite(v).all():raise ValueError(f'{p}预测包含非有限值')
            lo,hi=BOUNDS[p];raw=v.copy();v=np.clip(np.maximum(v,1e-6),lo,hi)
            for j in np.flatnonzero(v!=raw):
                self.clip_records.append({'Alloy':f"{alloy['id']}#",'strain':float(strains[j]),'parameter':p,'raw':float(raw[j]),'clipped':float(v[j])})
            result[p]=v
        return pd.DataFrame(result)

def flow_stress(params,T,rate):
    """Arrhenius双曲正弦关系，Q由kJ/mol换算为J/mol。"""
    exponent=(np.log(rate)+params['Q'].to_numpy(dtype=np.float64)*1000/(8.314*(T+273.15))-params['lnA'].to_numpy(dtype=np.float64))/params['n'].to_numpy(dtype=np.float64)
    log_asinh=np.logaddexp(exponent,np.logaddexp(2*exponent,0.)/2)
    stress=log_asinh/params['α'].to_numpy(dtype=np.float64)
    if not np.isfinite(stress).all() or np.any(stress<=0):raise ValueError('应力计算无效')
    return stress

def dmm_values(params,stress):
    """同一应变和工艺窗口下参数固定，对Arrhenius关系解析求导。
    m=d ln(sigma)/d ln(rate); eta=2m/(1+m);
    xi=d ln[m/(m+1)]/d ln(rate)+m。
    """
    x=params['α'].to_numpy(dtype=np.float64)*stress;n=params['n'].to_numpy(dtype=np.float64);p=np.tanh(x)
    m=p/(n*x);eta=2*m/(1+m)
    xi=(m*m+(1-p*p)/n)/(1+m)
    return m,eta,xi

def metrics(true,pred):
    a=np.asarray(true,float);b=np.asarray(pred,float)
    if len(a)==0:return {'R2':np.nan,'MAE':np.nan,'MRE(%)':np.nan,'RMSE':np.nan}
    err=a-b;mask=a!=0
    return {'R2':r2_score(a,b) if len(a)>1 and len(np.unique(a))>1 else np.nan,
            'MAE':float(np.mean(np.abs(err))),
            'MRE(%)':float(np.mean(np.abs(err[mask]/a[mask]))*100) if mask.any() else np.nan,
            'RMSE':float(np.sqrt(np.mean(err**2)))}

def parameter_plot(df,p,path,ax=None):
    with plt.rc_context(STYLE):
        own=ax is None
        if own:fig,ax=plt.subplots(figsize=(6,6),dpi=300)
        ax.plot(df['ε'],df[p],color='#1f77b4',marker='o',lw=2,ms=6,label='Experimental data')
        ax.plot(df['ε'],df[p+'_pred'],color='#d62728',marker='s',lw=2,ms=6,label='Predicted data')
        labels={'Q':'Q (kJ/mol)','α':'α (MPa⁻¹)','n':'n','lnA':'ln A'}
        ax.set_xlabel('True Strain',fontsize=26 if own else 16)
        ax.set_ylabel(labels[p],fontsize=26 if own else 16)
        ax.tick_params(labelsize=20 if own else 12)
        ax.legend(frameon=False,fontsize=15 if own else 11,loc='best')
        ax.grid(False)
        if own:
            fig.tight_layout();fig.savefig(path,dpi=300,facecolor='white');plt.close(fig)

def normalize_curves(df):
    required=['温度','应变速率','真应变','应力值']
    if not set(required).issubset(df.columns):raise ValueError(f'应力数据缺少列：{set(required)-set(df.columns)}')
    f=df[required].copy().apply(pd.to_numeric,errors='raise')
    if not np.isfinite(f.to_numpy()).all():raise ValueError('应力数据含空值或非有限值')
    f['温度']=f['温度'].round(6);f['应变速率']=f['应变速率'].round(12);f['真应变']=f['真应变'].round(8)
    if f.duplicated(required[:3]).any():raise ValueError('温度、速率、应变组合存在重复，需核对源数据')
    return f.sort_values(required[:3]).reset_index(drop=True)

def group_curve(df,T,r):
    return df[np.isclose(df['温度'],T,rtol=0,atol=1e-6)&np.isclose(df['应变速率'],r,rtol=0,atol=1e-12)].sort_values('真应变')

def common_strain_window(ex,ml,fem):
    numerical=ml[ml['真应变']>0]
    if any(len(f)==0 for f in [ex,numerical,fem]):return None
    lower=max(.05,float(ex['真应变'].min()),float(numerical['真应变'].min()),float(fem['真应变'].min()))
    upper=min(float(ex['真应变'].max()),float(numerical['真应变'].max()),float(fem['真应变'].max()))
    if upper<lower-1e-8:return None
    def keep(f):return f[(f['真应变']>=lower-1e-8)&(f['真应变']<=upper+1e-8)].copy()
    ec,mc,fc=keep(ex),keep(numerical),keep(fem)
    if any(len(f)==0 for f in [ec,mc,fc]):return None
    origin=ml[ml['真应变']==0]
    if len(origin):mc=pd.concat([origin,mc],ignore_index=True)
    return ec,mc,fc,lower,upper

def stress_plot(T,r,ex,ml,fem,path,ml_label='ML'):
    common=common_strain_window(ex,ml,fem)
    if common is None:return False
    ex,ml,fem,lower,upper=common
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(10,8),dpi=300)
        ax.set_position([.15,.15,.75,.75])
        for f,label,c,ls,marker in [(ex,'Experimental','#222222','-',None),(ml,ml_label,'#1f77b4','-',None),(fem,'FEM-corrected','#d62728','--',None)]:
            if len(f):ax.plot(f['真应变'],f['应力值'],label=label,color=c,linestyle=ls,marker=marker,lw=3)
        if 0<len(ex)<=2:
            ax.lines[0].set_linestyle('None');ax.lines[0].set_marker('o');ax.lines[0].set_markersize(8)
        ax.set_title(f'Temperature: {T:g} °C, Strain Rate: {r:g} s$^{{-1}}$',fontsize=22,fontweight='bold',pad=20)
        ax.set_xlabel('True Strain',fontsize=20,fontweight='bold',labelpad=10)
        ax.set_ylabel('True Stress (MPa)',fontsize=20,fontweight='bold',labelpad=10)
        ax.tick_params(labelsize=16,width=1.5)
        for spine in ax.spines.values():spine.set_linewidth(1.5)
        ax.set_xlim(0,upper);ax.set_ylim(bottom=0);ax.legend(frameon=False,fontsize=16)
        fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.1);plt.close(fig)
    return True

def parse_values(text):
    text=text.strip().replace('，',',').replace('；',',')
    if ':' in text:
        parts=[float(x) for x in text.split(':')]
        if len(parts)!=3:raise ValueError('应变区间格式为 起点:步长:终点，例如0.05:0.05:0.80。')
        start,step,end=parts
        if step<=0 or end<start or (end-start)/step>2000:raise ValueError('数值区间或步长不合适。')
        values=np.round(start+np.arange(int(np.floor((end-start)/step+1e-8))+1)*step,10).tolist()
    else:values=[float(x) for x in re.split(r'[,;\s]+',text) if x]
    if not values or not np.isfinite(values).all():raise ValueError('请输入有限数值，多个数值用逗号分隔。')
    return sorted(set(values))

def read_parameter_reference(path):
    track(path);df=pd.read_excel(path) if Path(path).suffix.lower()=='.xlsx' else read_csv(path)
    df=df.rename(columns={'True Strain':'ε','Strain':'ε','alpha':'α','ln A':'lnA','Ln(A)':'lnA','LNA':'lnA'})
    required=['ε']+PARAMS
    if not set(required).issubset(df.columns):raise ValueError('参数参照表须包含 ε、Q、α、n、lnA，Q的单位为kJ/mol。')
    df=df[required].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.to_numpy()).all() or df['ε'].duplicated().any():raise ValueError('参数参照表存在空值或重复应变。')
    return df

def read_curve_reference(path):
    df=read_csv(path)
    aliases={'Temperature':'温度','Temperature (°C)':'温度','实际温度(℃)':'温度',
             'strain_rate':'应变速率','Strain rate':'应变速率','实际应变速率(s^-1)':'应变速率',
             'True Strain':'真应变','True strain':'真应变','strain':'真应变','应变量(ε)':'真应变',
             'True Stress':'应力值','True stress':'应力值','stress':'应力值','流变应力(σ/MPa)':'应力值'}
    return normalize_curves(df.rename(columns={k:v for k,v in aliases.items() if k in df.columns and v not in df.columns}))

def with_origin(df):
    row={c:np.nan for c in df.columns};row.update({'温度':float(df.iloc[0]['温度']),'应变速率':float(df.iloc[0]['应变速率']),
        '真应变':0.,'应力值':0.})
    return pd.DataFrame([row]+df.to_dict('records'),columns=df.columns)

def png_of(function,*args,**kwargs):
    buf=io.BytesIO();function(*args,path=buf,**kwargs);return buf.getvalue()

def predicted_parameter_plot(df,p,path):
    if p in df.columns:return parameter_plot(df,p,path)
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(6,6),dpi=300)
        ax.plot(df['ε'],df[p+'_pred'],color='#d62728',marker='s',lw=2,ms=6,label='Predicted data')
        ax.set_xlabel('True Strain',fontsize=26);ax.set_ylabel({'Q':'Q (kJ/mol)','α':'α (MPa⁻¹)','n':'n','lnA':'ln A'}[p],fontsize=26)
        ax.tick_params(labelsize=20);ax.legend(frameon=False,fontsize=15);fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)

def pure_stress_plot(rate,temps,data,path,label='ML'):
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(10,8),dpi=300);ax.set_position([.15,.15,.75,.75])
        for T,color in zip(temps,plt.cm.tab10(np.linspace(0,1,len(temps)))):
            d=group_curve(data,T,rate)
            if len(d):ax.plot(d['真应变'],d['应力值'],color=color,lw=2.4,label=f'{T:g} °C')
        fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.93,.90),frameon=False,fontsize=13)
        ax.set_title(f'{label}, Strain Rate: {rate:g} s$^{{-1}}$',fontsize=22,fontweight='bold',pad=20)
        ax.set_xlabel('True Strain',fontsize=20,fontweight='bold',labelpad=10);ax.set_ylabel('True Stress (MPa)',fontsize=20,fontweight='bold',labelpad=10)
        ax.tick_params(labelsize=16,width=1.5);ax.set_xlim(0,float(data['真应变'].max()));ax.set_ylim(bottom=0)
        fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.1);plt.close(fig)

def processing_map_png(data,strain):
    d=data[np.isclose(data['真应变'],strain,rtol=1e-4,atol=1e-4)]
    T=d['温度'].to_numpy();lg=np.log10(d['应变速率'].to_numpy());points=np.column_stack([T,lg])
    xx,yy=np.meshgrid(np.linspace(T.min(),T.max(),400),np.linspace(lg.min(),lg.max(),400));fields=[]
    for column in ['功率耗散效率η','失稳系数ξ']:
        try:z=griddata(points,d[column].to_numpy(),(xx,yy),method='cubic')
        except Exception:z=None
        if z is None or np.isnan(z).any():z=griddata(points,d[column].to_numpy(),(xx,yy),method='linear')
        if not np.isfinite(z).all():raise ValueError('热加工图插值存在无效点，请检查工况节点。')
        fields.append(z)
    with plt.rc_context({'font.family':'Times New Roman','mathtext.fontset':'stix'}):
        fig,ax=plt.subplots(figsize=(6,6),dpi=300)
        contour=ax.contourf(xx,yy,fields[0],levels=50,cmap='jet')
        cbar=fig.colorbar(contour,ax=ax,orientation='vertical',pad=.1,shrink=.65);cbar.ax.tick_params(labelsize=14)
        inst=fields[1]<0;mask=np.ma.masked_where(~inst,np.ones_like(fields[1]))
        ax.pcolormesh(xx,yy,mask,cmap=ListedColormap(['gray']),alpha=.5,shading='auto')
        ax.set_xlabel('Temperature / ℃',fontsize=26);ax.set_ylabel(r'lg( $\dot{\varepsilon}$ / s$^{-1}$ )',fontsize=26)
        ax.tick_params(axis='both',labelsize=14);ax.set_xlim(T.min(),T.max());ax.set_ylim(lg.min(),lg.max());ax.set_box_aspect(1)
        plt.tight_layout();buf=io.BytesIO();fig.savefig(buf,dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
    return buf.getvalue()

def calculate(kind,cfg,model,cancel=None):
    def check():
        if cancel and cancel.is_set():raise InterruptedError('已停止计算。')
    alloy={'id':0,'composition':cfg['composition'],'T':(min(cfg['temperatures']),max(cfg['temperatures'])),
           'rate':(min(cfg['rates']),max(cfg['rates']))}
    result={'kind':kind,'images':{},'tables':{},'config':dict(cfg),'message':''}
    if kind=='parameters':
        ref=read_parameter_reference(cfg['parameter_ref']) if cfg['parameter_ref'] else None
        eps=ref['ε'].to_numpy() if ref is not None else np.asarray(cfg['strains'],float)
        pp=model.predict(alloy,eps);table=ref.copy() if ref is not None else pd.DataFrame({'ε':eps})
        for p in PARAMS:table[p+'_pred']=pp[p].to_numpy()
        result['tables']['本构参数.csv']=table;result['tables']['模型输入特征.csv']=model.inputs(alloy,eps)
        for p in PARAMS:
            check();result['images'][{'α':'alpha'}.get(p,p)+'.png']=png_of(predicted_parameter_plot,table,p)
        if ref is not None:result['tables']['本构参数预测误差.csv']=pd.DataFrame([{'参数':p,**metrics(table[p],table[p+'_pred'])}for p in PARAMS])
        return result
    if kind=='maps':
        if len(cfg['temperatures'])<2 or len(cfg['rates'])<2:raise ValueError('热加工图至少需要2个温度和2个应变速率。')
        pp=model.predict(alloy,np.asarray(cfg['strains'],float));frames=[]
        for T in cfg['temperatures']:
            for rate in cfg['rates']:
                check();stress=flow_stress(pp,T,rate);m,eta,xi=dmm_values(pp,stress)
                frames.append(pd.DataFrame({'真应变':cfg['strains'],'温度':T,'应变速率':rate,'应变速率敏感指数m':m,'功率耗散效率η':eta,'失稳系数ξ':xi}))
        data=pd.concat(frames,ignore_index=True).sort_values(['真应变','温度','应变速率']);data['lg_应变速率']=np.log10(data['应变速率'])
        result['tables']['热加工图数据.csv']=data[['真应变','温度','lg_应变速率','应变速率敏感指数m','功率耗散效率η','失稳系数ξ','应变速率']]
        for eps in cfg['strains']:check();result['images'][f'processing_map_strain_{eps:.2f}.png']=processing_map_png(data,eps)
        return result
    compare=bool(cfg['experimental_ref'] or cfg['fem_ref'])
    if compare and not (cfg['experimental_ref'] and cfg['fem_ref']):raise ValueError('三者比较须同时选择实验和FEM文件；仅预测时将两个文件均留空。')
    ex=read_curve_reference(cfg['experimental_ref']) if compare else None
    fe=read_curve_reference(cfg['fem_ref']) if compare else None
    eps=np.arange(5,int(round(max(cfg['strains'])*100))+1)/100.
    pp=model.predict(alloy,eps);raw=[];comp=[];ranges=[];fitted=[];dense=[];coefs=[]
    for T in cfg['temperatures']:
        for rate in cfg['rates']:
            check();stress=flow_stress(pp,T,rate);m,eta,xi=dmm_values(pp,stress)
            data=pd.DataFrame({'温度':T,'应变速率':rate,'真应变':eps,'应力值':stress,'应变速率敏感指数m':m,'功率耗散效率η':eta,'失稳系数ξ':xi})
            for p in PARAMS:data[p]=pp[p].to_numpy()
            data=with_origin(data);raw.append(data)
            if len(eps)>=6:
                coefficients=np.polyfit(eps,stress,5);poly=np.poly1d(coefficients)
                fn=pd.DataFrame({'温度':T,'应变速率':rate,'真应变':eps,'应力值':poly(eps)});fitted.append(with_origin(fn))
                fine=np.unique(np.concatenate([np.linspace(eps.min(),eps.max(),500),eps]))
                dense.append(with_origin(pd.DataFrame({'温度':T,'应变速率':rate,'真应变':fine,'应力值':poly(fine)})))
                coefs.append({'温度':T,'应变速率':rate,'拟合应变下限':eps.min(),'拟合应变上限':eps.max(),**{f'a{5-i}':v for i,v in enumerate(coefficients)}})
            if compare:
                ec=group_curve(ex,T,rate);fc=group_curve(fe,T,rate);window=common_strain_window(ec,data,fc)
                ranges.append({'温度':T,'应变速率':rate,'共同应变下限':window[3] if window else np.nan,'共同应变上限':window[4] if window else np.nan,'状态':'可比较' if window else '缺少三者共同数据'})
                if window is not None:comp.append(window[1])
            else:comp.append(data)
    allraw=pd.concat(raw,ignore_index=True).sort_values(['真应变','温度','应变速率']);data=pd.concat(comp,ignore_index=True) if comp else allraw.iloc[:0]
    result['tables']['原始预测.csv']=data.sort_values(['真应变','温度','应变速率'])
    result['tables']['原始完整网格.csv']=allraw
    if compare:
        result['tables']['共同应变范围.csv']=pd.DataFrame(ranges)
        paired=ex.rename(columns={'应力值':'Experimental'}).merge(fe.rename(columns={'应力值':'FEM-corrected'}),on=['温度','应变速率','真应变'])
        paired=paired.merge(data[data['真应变']>0][['温度','应变速率','真应变','应力值']].rename(columns={'应力值':'ML'}),on=['温度','应变速率','真应变'])
        result['tables']['共同应变点.csv']=paired;errors=[]
        for T in cfg['temperatures']:
            for rate in cfg['rates']:
                d=group_curve(paired,T,rate)
                for method in ['ML','FEM-corrected']:errors.append({'温度':T,'应变速率':rate,'方法':method,'匹配点数':len(d),**metrics(d['Experimental'],d[method])})
        result['tables']['原始应力误差.csv']=pd.DataFrame(errors)
    for rate in cfg['rates']:
        check();buf=io.BytesIO()
        ok=rate_plot(rate,cfg['temperatures'],ex,data,fe,buf) if compare else pure_stress_plot(rate,cfg['temperatures'],data,buf)
        if ok is not False:result['images'][f'raw_rate_{rate:g}.png']=buf.getvalue()
    if fitted:
        fit=pd.concat(fitted,ignore_index=True);smooth=pd.concat(dense,ignore_index=True)
        result['tables']['五次拟合数据.csv']=fit;result['tables']['五次拟合系数.csv']=pd.DataFrame(coefs)
        for rate in cfg['rates']:
            check();buf=io.BytesIO()
            ok=rate_plot(rate,cfg['temperatures'],ex,smooth,fe,buf,ml_label='ML (fifth-degree fit)') if compare else pure_stress_plot(rate,cfg['temperatures'],smooth,buf,label='ML (fifth-degree fit)')
            if ok is not False:result['images'][f'fifth_degree_rate_{rate:g}.png']=buf.getvalue()
        if compare:
            joined=paired.drop(columns=['ML']).merge(fit[fit['真应变']>0][['温度','应变速率','真应变','应力值']],on=['温度','应变速率','真应变']);rows=[]
            for T in cfg['temperatures']:
                for rate in cfg['rates']:
                    d=group_curve(joined,T,rate);rows.append({'温度':T,'应变速率':rate,'匹配点数':len(d),**metrics(d['Experimental'],d['应力值'])})
            result['tables']['五次拟合应力误差.csv']=pd.DataFrame(rows)
    else:result['message']='少于6个应变点，仅显示原始数据。'
    if not result['images']:result['message']='这些工况没有三者共同数据，请检查参照文件；原始预测数值可在数据页查看。'
    return result

class PredictionWindow:
    def __init__(self,root):
        self.root=root;self.queue=queue.Queue();self.model=None;self.loaded_dir=None;self.busy=False;self.cancel=threading.Event();self.closing=False;self.results={};self.photos={};self.pages={}
        root.title('铝合金预测 — XGBoost');root.geometry(f'{min(1260,root.winfo_screenwidth()-50)}x{min(900,root.winfo_screenheight()-80)}');root.minsize(970,640)
        style=ttk.Style(root);style.theme_use('clam');style.configure('TLabel',font=('Microsoft YaHei UI',10));style.configure('TButton',font=('Microsoft YaHei UI',10),padding=5)
        self.model_dir=tk.StringVar(value=str(Path(__file__).resolve().parent));self.status=tk.StringVar(value='填写一次公共参数，在右侧分别点击预测。结果不会自动保存。')
        top=ttk.Frame(root,padding=10);top.pack(fill='x');ttk.Label(top,text='模型目录').pack(side='left');ttk.Entry(top,textvariable=self.model_dir).pack(side='left',fill='x',expand=True,padx=8);ttk.Button(top,text='选择目录',command=self.browse_model).pack(side='left')
        pane=ttk.Panedwindow(root,orient='horizontal');pane.pack(fill='both',expand=True,padx=10)
        left=ttk.Frame(pane,width=390);pane.add(left,weight=0);right=ttk.Frame(pane);pane.add(right,weight=1)
        canvas=tk.Canvas(left,highlightthickness=0);scroll=ttk.Scrollbar(left,orient='vertical',command=canvas.yview);canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');canvas.pack(side='left',fill='both',expand=True);form=ttk.Frame(canvas,padding=8);wid=canvas.create_window((0,0),window=form,anchor='nw')
        form.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')));canvas.bind('<Configure>',lambda e:canvas.itemconfigure(wid,width=e.width));self.input_canvas=canvas
        self.composition={};box=ttk.LabelFrame(form,text='公共输入：元素含量 / wt.%',padding=8);box.pack(fill='x')
        default={'Cu':4.84,'Mg':.27,'Si':.17,'Mn':.33,'Zr':.2,'Er':.1}
        for i,element in enumerate(ELEMENTS):
            row,col=divmod(i,2);ttk.Label(box,text=element,width=4).grid(row=row,column=col*2,sticky='w',pady=3)
            v=tk.StringVar(value=f'{default.get(element,0):g}');self.composition[element]=v;ttk.Entry(box,textvariable=v,width=12).grid(row=row,column=col*2+1,sticky='ew',padx=(0,8));box.columnconfigure(col*2+1,weight=1)
        shared=ttk.LabelFrame(form,text='公共输入：工况与应变',padding=8);shared.pack(fill='x',pady=10)
        self.temperatures=tk.StringVar(value='350,390,430,470,510');self.rates=tk.StringVar(value='0.001,0.01,0.1,1,10');self.strains=tk.StringVar(value='0.10:0.10:0.80')
        for label,var in [('温度 / °C',self.temperatures),('应变速率 / s⁻¹',self.rates),('应变列表或起点:步长:终点',self.strains)]:
            ttk.Label(shared,text=label).pack(anchor='w');ttk.Entry(shared,textvariable=var).pack(fill='x',pady=(2,8))
        ttk.Label(shared,text='温度、速率：逗号分隔，自动组合工况。\n区间及中值自动由列表计算。\n应力从0.05开始，步长0.01，终点取列表最大应变。',wraplength=330).pack(anchor='w')
        self.descriptor=tk.StringVar();ttk.Label(shared,textvariable=self.descriptor,wraplength=330,foreground='#245b80').pack(anchor='w',pady=(8,0))
        for var in [self.temperatures,self.rates]:var.trace_add('write',lambda *args:self.update_descriptor())
        refs=ttk.LabelFrame(form,text='参照文件（可选，三项共用）',padding=8);refs.pack(fill='x')
        self.refs={}
        for key,label in [('parameter_ref','本构参数 XLSX / CSV'),('experimental_ref','实验应力 CSV'),('fem_ref','FEM应力 CSV')]:
            ttk.Label(refs,text=label).pack(anchor='w');row=ttk.Frame(refs);row.pack(fill='x',pady=(2,7));var=tk.StringVar();self.refs[key]=var
            ttk.Entry(row,textvariable=var).pack(side='left',fill='x',expand=True);ttk.Button(row,text='选取',command=lambda k=key:self.browse_ref(k)).pack(side='left',padx=(4,0))
        ttk.Label(refs,text='参数表有参照时按表内ε预测。\n应力对比时同时选实验和FEM，\n自动截取三者共同应变范围。',wraplength=330).pack(anchor='w')
        notebook=ttk.Notebook(right);notebook.pack(fill='both',expand=True)
        self.view=tk.StringVar(value='原始数据')
        for kind,title in [('parameters','本构参数预测'),('stress','流变应力预测'),('maps','热加工图预测')]:
            page=ttk.Frame(notebook,padding=8);notebook.add(page,text=title);bar=ttk.Frame(page);bar.pack(fill='x')
            predict=ttk.Button(bar,text='预测'+title.replace('预测',''),command=lambda k=kind:self.predict(k));predict.pack(side='left')
            save=ttk.Button(bar,text='保存当前结果',command=lambda k=kind:self.save(k),state='disabled');save.pack(side='right')
            if kind=='stress':
                mode=ttk.Combobox(bar,textvariable=self.view,values=['原始数据','五次多项式拟合'],state='readonly',width=20);mode.pack(side='left',padx=8);mode.bind('<<ComboboxSelected>>',lambda e:self.refresh_images('stress'))
            sub=ttk.Notebook(page);sub.pack(fill='both',expand=True,pady=(8,0));images=ttk.Frame(sub);tablepage=ttk.Frame(sub);sub.add(images,text='图像');sub.add(tablepage,text='数据')
            selected=tk.StringVar();selector=ttk.Combobox(images,textvariable=selected,state='readonly');selector.pack(fill='x',pady=5);selector.bind('<<ComboboxSelected>>',lambda e,k=kind:self.show_image(k))
            image_label=ttk.Label(images,text='点击上方按钮预测，结果直接显示于此。',anchor='center');image_label.pack(fill='both',expand=True);image_label.bind('<Configure>',lambda e,k=kind:self.show_image(k))
            data_selected=tk.StringVar();data_combo=ttk.Combobox(tablepage,textvariable=data_selected,state='readonly');data_combo.pack(fill='x',pady=5);data_combo.bind('<<ComboboxSelected>>',lambda e,k=kind:self.show_table(k))
            frame=ttk.Frame(tablepage);frame.pack(fill='both',expand=True);tree=ttk.Treeview(frame,show='headings');ys=ttk.Scrollbar(frame,orient='vertical',command=tree.yview);xs=ttk.Scrollbar(tablepage,orient='horizontal',command=tree.xview)
            tree.configure(yscrollcommand=ys.set,xscrollcommand=xs.set);ys.pack(side='right',fill='y');tree.pack(fill='both',expand=True);xs.pack(fill='x')
            ttk.Label(tablepage,text='界面最多预览500行；保存时输出全部数据。').pack(anchor='w')
            self.pages[kind]={'predict':predict,'save':save,'selector':selector,'selected':selected,'image_label':image_label,'data_combo':data_combo,'data_selected':data_selected,'tree':tree}
        bottom=ttk.Frame(root,padding=10);bottom.pack(fill='x');self.progress=ttk.Progressbar(bottom,mode='indeterminate');self.progress.pack(fill='x')
        ttk.Label(bottom,textvariable=self.status,wraplength=1200).pack(anchor='w',pady=(6,0));root.protocol('WM_DELETE_WINDOW',self.close);root.after(80,self.poll);self.update_descriptor()

    def browse_model(self):
        p=filedialog.askdirectory(parent=self.root)
        if p:self.model_dir.set(p)
    def browse_ref(self,key):
        p=filedialog.askopenfilename(parent=self.root,filetypes=[('Data','*.csv *.xlsx'),('All','*.*')])
        if p:self.refs[key].set(p)
    def update_descriptor(self):
        try:
            T=parse_values(self.temperatures.get());r=parse_values(self.rates.get())
            if min(r)<=0:raise ValueError()
            lg=np.log10(r)
            self.descriptor.set(f'T区间 {min(T):g}–{max(T):g} °C；跨度 {max(T)-min(T):g}；中值 {np.mean([min(T),max(T)]):g}\nlg速率跨度 {max(lg)-min(lg):g}；中值 {np.mean([min(lg),max(lg)]):g}')
        except Exception:self.descriptor.set('请输入有效温度与正应变速率。')
    def inputs(self):
        cfg={'composition':{k:float(v.get()) for k,v in self.composition.items()},'temperatures':parse_values(self.temperatures.get()),'rates':parse_values(self.rates.get()),'strains':parse_values(self.strains.get()),**{k:v.get().strip() for k,v in self.refs.items()}}
        if not np.isfinite(list(cfg['composition'].values())).all() or min(cfg['composition'].values())<0 or sum(cfg['composition'].values())>=100:raise ValueError('元素质量分数必须非负且合计小于100%。')
        if min(cfg['temperatures'])<=-273.15 or min(cfg['rates'])<=0:raise ValueError('温度须高于绝对零度，应变速率须为正数。')
        if any(e<.05 or abs(e*100-round(e*100))>1e-7 for e in cfg['strains']):raise ValueError('应变须不小于0.05，并位于0.01网格上。')
        return cfg
    def predict(self,kind):
        if self.busy:return
        try:cfg=self.inputs();folder=Path(self.model_dir.get())
        except Exception as e:messagebox.showerror('检查输入',str(e),parent=self.root);return
        self.busy=True;self.cancel.clear();self.progress.start(12);self.status.set('正在预测……')
        for page in self.pages.values():page['predict'].configure(state='disabled')
        def worker():
            try:
                if self.model is None or self.loaded_dir!=str(folder):
                    SOURCES.clear();self.model=AlloyPredictor(folder);self.loaded_dir=str(folder)
                result=calculate(kind,cfg,self.model,self.cancel)
                result['model_directory']=str(folder);result['features']=list(self.model.features)
                result['source_files']=list({item['path']:item for item in SOURCES}.values())
                self.queue.put(('done',kind,result))
            except Exception as e:traceback.print_exc();self.queue.put(('error',kind,str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def poll(self):
        try:
            while True:
                event,kind,value=self.queue.get_nowait();self.busy=False;self.progress.stop()
                for page in self.pages.values():page['predict'].configure(state='normal')
                if event=='error':
                    self.status.set(value)
                    if not self.closing:messagebox.showerror('预测未完成',value,parent=self.root)
                else:
                    self.results[kind]=value;self.pages[kind]['save'].configure(state='normal');self.refresh_images(kind)
                    names=list(value['tables']);self.pages[kind]['data_combo'].configure(values=names)
                    if names:self.pages[kind]['data_selected'].set(names[0]);self.show_table(kind)
                    self.status.set(value['message'] or '预测完成，结果仅在内存中；需要时点击“保存当前结果”。')
        except queue.Empty:pass
        if self.closing and not self.busy:self.root.destroy();return
        self.root.after(80,self.poll)
    def refresh_images(self,kind):
        if kind not in self.results:return
        names=list(self.results[kind]['images'])
        if kind=='stress':names=[n for n in names if n.startswith('raw_' if self.view.get()=='原始数据' else 'fifth_degree_')]
        page=self.pages[kind];page['selector'].configure(values=names)
        if names:page['selected'].set(names[0]);self.show_image(kind)
        else:page['selected'].set('');page['image_label'].configure(image='',text='当前展示方式没有可绘制的数据。')
    def show_image(self,kind):
        if kind not in self.results:return
        page=self.pages[kind];content=self.results[kind]['images'].get(page['selected'].get())
        if not content:return
        with Image.open(io.BytesIO(content)) as original:
            picture=original.copy();picture.thumbnail((max(300,page['image_label'].winfo_width()-12),max(240,page['image_label'].winfo_height()-12)),Image.Resampling.LANCZOS)
        self.photos[kind]=ImageTk.PhotoImage(picture);page['image_label'].configure(image=self.photos[kind],text='')
    def show_table(self,kind):
        if kind not in self.results:return
        page=self.pages[kind];df=self.results[kind]['tables'].get(page['data_selected'].get())
        if df is None:return
        tree=page['tree'];tree.delete(*tree.get_children());tree.configure(columns=list(df.columns))
        for name in df.columns:tree.heading(name,text=name);tree.column(name,width=105,anchor='center')
        for row in df.head(500).itertuples(index=False,name=None):tree.insert('','end',values=[f'{x:.8g}' if isinstance(x,(float,np.floating)) else x for x in row])
    def save(self,kind):
        if kind not in self.results:return
        destination=filedialog.askdirectory(parent=self.root,title='选择保存位置')
        if not destination:return
        label={'parameters':'本构参数','stress':'流变应力','maps':'热加工图'}[kind];folder=Path(destination)/(label+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        try:
            folder.mkdir();result=self.results[kind]
            for name,df in result['tables'].items():df.to_csv(folder/name,index=False,encoding='utf-8-sig',float_format='%.12g')
            for name,content in result['images'].items():(folder/name).write_bytes(content)
            info={'inputs':result['config'],'model_dir':result['model_directory'],'feature_columns':result['features'],'source_files':result['source_files'],'dpi':300,
                  'note':'五次拟合只改变应力展示；热加工图使用原始Arrhenius响应；原点不参与拟合、误差和图谱计算。'}
            (folder/'预测设置.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8');self.status.set(f'已保存到 {folder}')
        except Exception as e:messagebox.showerror('保存失败',str(e),parent=self.root)
    def close(self):
        if self.busy:self.closing=True;self.cancel.set();self.status.set('正在停止……')
        else:self.root.destroy()

def rate_plot(r,temps,ex,ml,fem,path,ml_label='ML'):
    common={T:common_strain_window(group_curve(ex,T,r),group_curve(ml,T,r),group_curve(fem,T,r)) for T in temps}
    common={T:v for T,v in common.items() if v is not None}
    if not common:return False
    temps=list(common)
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(10,8),dpi=300);ax.set_position([.15,.15,.75,.75])
        colors=plt.cm.tab10(np.linspace(0,1,len(temps)))
        for T,c in zip(temps,colors):
            ec,mc,fc,lower,upper=common[T]
            for f,ls in [(mc,':'),(fc,'--'),(ec,'-')]:
                if len(f):ax.plot(f['真应变'],f['应力值'],color=c,lw=2.4,ls=ls if len(f)>2 else 'None',marker=None if len(f)>2 else 'o')
        cl=fig.legend([Line2D([],[],color=c,lw=2.4) for c in colors],[f'{T:g} °C' for T in temps],frameon=False,fontsize=13,loc='upper left',bbox_to_anchor=(.93,.90))
        present=[(label,ls) for label,ls,data in [('Experimental','-',ex),(ml_label,':',ml),('FEM-corrected','--',fem)]
                 if any(len(group_curve(data,T,r)) for T in temps)]
        ax.legend([Line2D([],[],color='black',lw=2.4,ls=ls)for label,ls in present],[label for label,ls in present],frameon=False,fontsize=14,loc='lower left')
        ax.set_title(f'Strain Rate: {r:g} s$^{{-1}}$',fontsize=22,fontweight='bold',pad=20)
        ax.set_xlabel('True Strain',fontsize=20,fontweight='bold',labelpad=10);ax.set_ylabel('True Stress (MPa)',fontsize=20,fontweight='bold',labelpad=10)
        ax.tick_params(labelsize=16,width=1.5);ax.set_xlim(0,max(v[4] for v in common.values()));ax.set_ylim(bottom=0)
        fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.1);plt.close(fig)
    return True

if __name__=='__main__':
    root=tk.Tk();PredictionWindow(root);root.mainloop()

