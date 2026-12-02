import streamlit as st
import pandas as pd
from engine import generate,train,search,analytics
st.set_page_config(page_title='IronGate | Quadax Claims Intelligence',layout='wide')
@st.cache_resource
def load():
 d,l=generate(); t,m=train(d); return d,l,t,m
d,lines,t,metrics=load()
st.title('Claims & Denial Management Intelligence')
st.markdown('**Prepared for Quadax | IronGate Data Solutions LLC**')
st.caption('Independent concept demonstration • fictional records and policies • simulated Cortex capabilities • no live Snowflake connection')
st.subheader('Prevent denials. Accelerate reimbursement. Optimize revenue recovery.')
client=st.sidebar.selectbox('Illustrative client scope',['All clients']+sorted(d.client.unique()))
if client!='All clients': d=d[d.client==client]; t=t[t.client==client]
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','Denial Management','Predictive Intelligence','Revenue Recovery Copilot','Technology & Value'])
def retrieval(q):
 hits=search(q)
 if not hits: st.info('No matching fictional document found.')
 for title,body,score in hits: st.markdown(f'**{title}** — relevance {score:.2f}'); st.write(body)
def table(q):
 a=analytics(d,q)
 if a is None: st.info('Try grouping by payer, client, procedure, denial reason or month. This demo does not support arbitrary questions.')
 else: st.dataframe(a,hide_index=True,use_container_width=True)
def queue():
 threshold=st.slider('Denial probability threshold',0.,1.,.25); a=t[t.risk>=threshold].sort_values('risk',ascending=False); st.write(f'{len(a):,} historical holdout claims above threshold'); cols=['claim_id','client','payer','charge','risk','predicted_days']; st.dataframe(a[cols].head(200),hide_index=True); st.download_button('Export full filtered review queue',a[cols].to_csv(index=False),'review_queue.csv')
if page=='Executive Overview':
 c=st.columns(4); c[0].metric('Claims',f'{len(d):,}'); c[1].metric('Denial rate',f'{d.denied.mean():.1%}'); c[2].metric('Simulated payments',f'${d.paid.sum():,.0f}'); c[3].metric('Denied billed amount',f'${d.loc[d.denied==1,"charge"].sum():,.0f}'); st.line_chart(d.groupby(d.date.dt.strftime('%Y-%m')).denied.mean()); table('by payer'); st.caption('Denied billed amount is not collectible revenue. Payment days include simulated eventual resolution; no live balances.')
elif page=='Ask Your Data': table(st.text_input('Supported analytics question','Show denial rates by payer'))
elif page=='Ask Your Knowledge': retrieval(st.text_input('Search fictional billing guidance','Authorization appeal'))
elif page=='Denial Management':
 st.bar_chart(d[d.denied==1].denial_reason.value_counts()); table('denial reason'); queue()
elif page=='Predictive Intelligence':
 st.caption('Chronological holdout; 90-day training gap; only pre-submission features. Metrics are global, not client-specific.'); st.json(metrics); queue()
elif page=='Revenue Recovery Copilot':
 q=st.text_input('Explore an issue','Authorization denial by payer'); table(q); retrieval(q); st.write('Suggested next step: review flagged historical claims and verify requirements with authorized staff.'); queue()
else:
 st.header('Bring AI to your data. Not your data to AI.'); st.write('Save time. Reduce costs. Minimize security risks.'); st.table(pd.DataFrame({'Local prototype':['Grouped analytics','TF-IDF retrieval','ML models','Deterministic copilot','Streamlit'],'Proposed Snowflake':['Cortex Analyst','Cortex Search','Snowpark ML','Cortex Agents','Streamlit in Snowflake']})); st.caption('Production design requires per-client row access policies, role-based permissions, audit logging and model validation. Sidebar filtering is not security isolation.'); n=st.number_input('Annual claims',min_value=0,value=1000000); rate=st.slider('Denial rate (%)',0.,100.,10.); reduction=st.slider('Relative preventable denial reduction (%)',0.,100.,10.); value=st.number_input('Net recoverable value per avoided denial ($)',min_value=0,value=75); cost=st.number_input('Annual program costs ($)',min_value=0,value=150000); gross=n*rate/100*reduction/100*value; st.metric('Illustrative annual net value',f'${gross-cost:,.0f}'); st.caption('Scenario assumptions only, not Quadax financial estimates.')
