import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
REASONS=['Eligibility','Authorization','Coding','Duplicate','Timely filing','Missing documentation','Coverage','Coordination of benefits','Modifier','Provider enrollment','Medical necessity','Invalid identifier','Invalid date','Bundling','Referral','Benefit limit','Place of service','Contract mismatch','Enrollment mismatch','Other']
FEATURES=['client','payer','procedure','charge','line_count','missing_docs','auth_missing','eligibility_issue']
def generate(n=300000):
 r=np.random.default_rng(42); i=np.arange(n); dates=pd.Timestamp('2024-01-01')+pd.to_timedelta(np.sort(r.integers(0,731,n)),unit='D'); counts=np.full(n,2); counts[:n//2]=3; r.shuffle(counts)
 d=pd.DataFrame({'claim_id':i+1,'date':dates,'client':[f'Client {x:02}' for x in r.integers(1,26,n)],'payer':[f'Payer {x:02}' for x in r.integers(1,16,n)],'procedure':r.choice(['Lab','Imaging','Office','Surgery','Therapy'],n),'charge':r.lognormal(7,0.8,n).round(2),'line_count':counts,'missing_docs':r.binomial(1,.12,n),'auth_missing':r.binomial(1,.09,n),'eligibility_issue':r.binomial(1,.08,n)})
 z=-2.9+1.6*d.missing_docs+2*d.auth_missing+2.1*d.eligibility_issue+.00015*d.charge+.3*(d.procedure=='Surgery')+.5*(d.payer=='Payer 03'); d['denied']=r.binomial(1,1/(1+np.exp(-z))); d['denial_reason']=np.where(d.denied,np.where(d.eligibility_issue,'Eligibility',np.where(d.auth_missing,'Authorization',np.where(d.missing_docs,'Missing documentation',r.choice(REASONS,n)))),'None'); d['payment_days']=np.maximum(1,np.round(18+14*d.missing_docs+16*d.auth_missing+12*d.eligibility_issue+12*d.denied+.001*d.charge+r.normal(0,8,n))).astype(int); d['paid']=np.where(d.denied,0,d.charge*.67).round(2)
 ids=np.repeat(i,counts); lines=pd.DataFrame({'claim_id':ids+1,'line_number':np.arange(len(ids))-np.repeat(np.cumsum(counts)-counts,counts)+1,'charge':np.asarray(d.charge)[ids]/counts[ids]}); return d,lines

def train(d):
 cut=d.date.min()+pd.Timedelta(days=550); train=d[d.date<cut-pd.Timedelta(days=90)]; test=d[d.date>=cut].copy(); metrics={}
 for target in ['denied','payment_days']:
  prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),FEATURES[:3]),('num',StandardScaler(),FEATURES[3:])]); m=make_pipeline(prep,LogisticRegression(max_iter=200) if target=='denied' else Ridge(alpha=10)); m.fit(train[FEATURES],train[target]); p=m.predict_proba(test[FEATURES])[:,1] if target=='denied' else m.predict(test[FEATURES]); test['risk' if target=='denied' else 'predicted_days']=p
  base=np.full(len(test),train[target].mean()); metrics[target]={'train':len(train),'test':len(test),**({'auc':roc_auc_score(test[target],p),'brier':brier_score_loss(test[target],p),'baseline':brier_score_loss(test[target],base)} if target=='denied' else {'mae':mean_absolute_error(test[target],p),'baseline':mean_absolute_error(test[target],base)})}
 return test,metrics
DOCS=[(f'DEMO-{i+1:02} | {reason}',f'Illustrative {reason.lower()} review: compare submitted claim with original records and applicable payer contract. Confirm {reason.lower()} requirements with authorized billing staff; document discrepancies and supporting evidence before any correction or appeal.') for i,reason in enumerate(REASONS)]+[(f'DEMO-{21+i:02} | {topic}',f'Illustrative {topic.lower()} workflow: assign an authorized reviewer, record claim identifiers and supporting records, verify actual payer deadlines and requirements, and obtain approval before submission.') for i,topic in enumerate(['Appeal preparation','Payment follow-up','Audit trail','Client access','Queue prioritization','Reconciliation','Documentation','Escalation','Quality review','Data governance'])]
def search(q):
 v=TfidfVectorizer(stop_words='english'); x=v.fit_transform([a+' '+b for a,b in DOCS]); s=cosine_similarity(v.transform([q]),x)[0]; return [(DOCS[i][0],DOCS[i][1],float(s[i])) for i in s.argsort()[::-1][:3] if s[i]>.01]
def analytics(d,q):
 q=q.lower(); group=next((c for c in ['payer','client','procedure','denial_reason'] if c.replace('_',' ') in q),None)
 if 'month' in q: d=d.assign(month=d.date.dt.strftime('%Y-%m')); group='month'
 if group is None: return None
 return d.groupby(group).agg(claims=('claim_id','size'),denial_rate=('denied','mean'),charges=('charge','sum'),paid=('paid','sum'),mean_payment_days=('payment_days','mean')).reset_index()
