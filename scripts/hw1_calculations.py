from datetime import date, datetime
import argparse
import json
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import yfinance as yf

# Q1: current Wikipedia table, count current components by year added from 2020.
url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
headers = {'User-Agent': 'Mozilla/5.0 (compatible; Homework research; contact none)'}
html = requests.get(url, headers=headers, timeout=30)
html.raise_for_status()
components = pd.read_html(StringIO(html.text), match='Date added')[0]
dates = pd.to_datetime(components['Date added'], errors='coerce')
q1_all_counts = dates[dates.dt.year >= 2020].dt.year.value_counts().sort_index()
q1_counts = q1_all_counts[q1_all_counts.index < 2026]

# Q2: end-exclusive Yahoo API; include Aug 21 by stopping Aug 22.
tickers = {'US S&P 500':'^GSPC','China Shanghai':'000001.SS','Hong Kong Hang Seng':'^HSI','Australia ASX 200':'^AXJO','India Nifty 50':'^NSEI','Canada TSX':'^GSPTSE','Germany DAX':'^GDAXI','UK FTSE 100':'^FTSE','Japan Nikkei 225':'^N225','Mexico IPC':'^MXX','Brazil Ibovespa':'^BVSP'}
q2 = {}
for name, ticker in tickers.items():
    frame = yf.download(ticker, start='2025-12-30', end='2026-08-22', auto_adjust=False, progress=False, threads=False)
    if frame.empty:
        q2[name] = {'ticker':ticker,'error':'empty download'}
        continue
    close = frame['Close']
    if isinstance(close, pd.DataFrame): close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    base = close.loc[close.index <= pd.Timestamp('2025-12-31')].dropna()
    end = close.loc[close.index <= pd.Timestamp('2026-08-21')].dropna()
    if base.empty or end.empty:
        q2[name] = {'ticker':ticker,'error':'missing boundary close','first':str(close.first_valid_index()),'last':str(close.last_valid_index())}
        continue
    q2[name] = {'ticker':ticker,'base_date':str(base.index[-1].date()),'base_close':float(base.iloc[-1]),'end_date':str(end.index[-1].date()),'end_close':float(end.iloc[-1]),'return_pct':float((end.iloc[-1]/base.iloc[-1]-1)*100)}

# Q3: pair consecutive record-high closes; trough and peak-to-trough calendar days.
sp = yf.download('^GSPC', start='1950-01-01', end='2026-12-08', auto_adjust=False, progress=False, threads=False)
if sp.empty: raise RuntimeError('^GSPC download empty')
close = sp['Close']
if isinstance(close, pd.DataFrame): close=close.iloc[:,0]
close=close.dropna(); close.index=pd.to_datetime(close.index).tz_localize(None)
records=[]; high=float('-inf')
for dt, value in close.items():
    if float(value)>high:
        high=float(value); records.append((dt,float(value)))
corrections=[]
for (peak_date,peak),(next_date,_) in zip(records,records[1:]):
    segment=close.loc[(close.index>=peak_date)&(close.index<next_date)]
    if len(segment)==0: continue
    trough_date=segment.idxmin(); low=float(segment.min()); drawdown=(peak-low)/peak*100
    if drawdown>=5:
        corrections.append({'peak_date':peak_date.date().isoformat(),'trough_date':trough_date.date().isoformat(),'recovery_ath':next_date.date().isoformat(),'drawdown_pct':drawdown,'duration_days':(trough_date-peak_date).days})
q3={}
for col in ['duration_days','drawdown_pct']:
    q3[col]={str(p):float(pd.Series([x[col] for x in corrections]).quantile(p)) for p in [0.25,0.5,0.75]}
q3['n_corrections']=len(corrections)
q3['largest10']=sorted(corrections,key=lambda x:x['drawdown_pct'],reverse=True)[:10]

# Q4: most recent 25 yfinance earnings dates, positive surprises only.
earn=yf.Ticker('AMZN').get_earnings_dates(limit=100)
earn.index = pd.to_datetime(earn.index).tz_localize(None).normalize()
earn = earn.loc[(earn.index >= '2020-10-29') & (earn.index <= '2026-10-29')]
prices=yf.download('AMZN',start='2020-10-28',end='2026-08-22',auto_adjust=False,progress=False,threads=False)
close=prices['Close']
if isinstance(close,pd.DataFrame): close=close.iloc[:,0]
close=close.dropna(); close.index=pd.to_datetime(close.index).tz_localize(None)
earnings=[]
for idx,row in earn.iterrows():
    event_date=pd.Timestamp(idx).tz_localize(None).normalize()
    # Preserve the homework's as-of window: the next report was future then.
    if event_date > pd.Timestamp('2026-08-21'):
        earnings.append({'event_date':event_date.date().isoformat(),'surprise_pct':None,'note':'future report at HW1 cutoff; exclude from calculations'})
        continue
    if pd.isna(row.get('Surprise(%)')): continue
    if event_date not in close.index:
        earnings.append({'event_date':event_date.date().isoformat(),'surprise_pct':float(row['Surprise(%)']),'error':'event date not trading session'})
        continue
    i=close.index.get_loc(event_date)
    if isinstance(i,slice) or i==0 or i+1>=len(close):
        earnings.append({'event_date':event_date.date().isoformat(),'surprise_pct':float(row['Surprise(%)']),'error':'no surrounding 3 sessions'})
        continue
    ret=float((close.iloc[i+1]/close.iloc[i-1]-1)*100)
    earnings.append({'event_date':event_date.date().isoformat(),'surprise_pct':float(row['Surprise(%)']),'day1':close.index[i-1].date().isoformat(),'day2':event_date.date().isoformat(),'day3':close.index[i+1].date().isoformat(),'return_2d_pct':ret})
matched=[x for x in earnings if 'return_2d_pct' in x]
positive=[x for x in matched if x['surprise_pct']>0]
q4={'yfinance_earnings_rows':len(earn),'earnings_with_surprise':sum(x.get('surprise_pct') is not None for x in earnings),'matched_rows':len(matched),'positive_matched_rows':len(positive),'median_positive_return_pct':float(pd.Series([x['return_2d_pct'] for x in positive]).median()) if positive else None,'correlation_surprise_return_positive_only':float(pd.DataFrame(positive)[['surprise_pct','return_2d_pct']].corr().iloc[0,1]) if len(positive)>1 else None,'correlation_surprise_return_all_matched':float(pd.DataFrame(matched)[['surprise_pct','return_2d_pct']].corr().iloc[0,1]) if len(matched)>1 else None,'rows':earnings}

# Q6: exploratory, actual download of the suggested series; not used in the model.
extra_tickers=['^VIX','SPY','XLK','XLF','^TNX']
extra=yf.download(extra_tickers,start='2018-01-01',auto_adjust=False,progress=False,threads=False,group_by='ticker')
today_ny=pd.Timestamp(datetime.now(ZoneInfo('America/New_York')).date())
extra=extra.loc[extra.index.normalize() < today_ny]
q6={'source':'Yahoo Finance via yfinance','requested_start':'2018-01-01','series':{}}
for ticker in extra_tickers:
    try:
        one=extra[ticker]
        close_series=one['Close'].dropna()
        q6['series'][ticker]={'rows':int(len(one)),'valid_close_rows':int(len(close_series)),'missing_close_rows':int(one['Close'].isna().sum()),'first_close_date':str(close_series.index[0].date()),'last_close_date':str(close_series.index[-1].date()),'last_close':float(close_series.iloc[-1])}
    except (KeyError, IndexError, TypeError) as exc:
        q6['series'][ticker]={'error':f'{type(exc).__name__}: {exc}'}

result = {'q1_full_year_counts':{str(k):int(v) for k,v in q1_counts.items()},'q1_partial_2026_count':int(q1_all_counts.get(2026,0)),'q1_answer_years':q1_counts[q1_counts==q1_counts.max()].index.tolist(),'q2':q2,'q2_count_better_than_us':sum(v.get('return_pct',float('-inf'))>q2['US S&P 500'].get('return_pct',float('inf')) for k,v in q2.items() if k!='US S&P 500'),'q3':q3,'q4':q4,'q6':q6}
parser = argparse.ArgumentParser(description='Recalculate Zoomcamp 2026 HW1 answers from current public sources')
parser.add_argument('--output', default='results/hw1_calculations.json')
args = parser.parse_args()
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
