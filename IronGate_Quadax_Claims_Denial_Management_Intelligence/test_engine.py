from engine import *
import json
if __name__=='__main__':
 d,l=generate(); assert len(d)==300000 and len(l)==750000; assert abs(l.charge.sum()-d.charge.sum())<.01; assert len(DOCS)==30; t,m=train(d); assert len(t)>0 and m['denied']['auc']>.5; assert len(analytics(d,'by payer'))==15; assert search('authorization'); assert analytics(d,'unknown') is None; print(json.dumps(m,indent=2)); print('PASS')
