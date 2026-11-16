"""Check the publishable tree for accidental data/credential/path inclusion.

This is a disclosure guard, not a guarantee that arbitrary future data releases
are anonymous. Review every changed data file before publication.
"""
from pathlib import Path
import csv,hashlib,json,re,subprocess
ROOT=Path(__file__).resolve().parents[1]
def main():
 found=subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT,capture_output=True,text=True,check=True)
 paths=[ROOT/n for n in found.stdout.split('\0') if n and (ROOT/n).exists()]
 violations=[];csvs=[]
 forbidden={'.parquet','.joblib','.pkl','.pickle','.npz','.xlsx','.xls','.mat','.pem','.key','.pdf','.png','.svg'}
 patterns=[r'/Users/[^\s]+',r'/home/[^\s]+',r'C:\\Users\\',r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',r'github_pat_[A-Za-z0-9_]{20,}',r'ghp_[A-Za-z0-9]{20,}',r'(?<![A-Za-z0-9])olp_[A-Za-z0-9_-]{16,}',r'(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{25,}',r'xox[baprs]-[A-Za-z0-9-]{20,}']
 protected={'participant_id','source_row_id','window_row_id','event_row_id','fliers_json','flier_index','participant_mean_risk'}
 # data/reproduction holds the deliberately released, pseudonymised reproduction data (see its DATA.md).
 # Pseudonymous participant/event keys are allowed there; linkage and identifying fields are not.
 release=ROOT/'data'/'reproduction'
 release_forbidden={'source_excel_row','source_row_id','birth_year','license_year','country_raw','country_missing','duration_seconds',
                    'recorded_year','age_source','experience_source','duration_qc_role','progress','license_yes',
                    'prolific_pid','prolific_id','responseid','ipaddress','locationlatitude','locationlongitude','recipientemail'}
 # The stimulus frame embedded in Supplementary Fig. S2a (an IPG CarMaker rendering; no participant data).
 allowed_binary={'presentation/assets/driver_view_screenshot.png':'3628c0b74ec6734b65a728dd31cad01a74492ea04b3fdbed1801a9c51282c5bb'}
 for p in paths:
  rel=p.relative_to(ROOT).as_posix()
  if rel in allowed_binary:
   if hashlib.sha256(p.read_bytes()).hexdigest()!=allowed_binary[rel]:violations.append({'file':rel,'reason':'allowed asset changed; review before publication'})
   continue
  in_release=release in p.parents
  if in_release and p.suffix.lower() in {'.parquet','.csv'}:
   if p.suffix.lower()=='.parquet':
    import pyarrow.parquet as pq
    names={n.lower() for n in pq.read_schema(p).names}
   else:
    with p.open(newline='') as f:names={n.lower() for n in next(csv.reader(f),[])}
   if names&release_forbidden:violations.append({'file':str(p.relative_to(ROOT)),'reason':'identifying field in release data: '+', '.join(sorted(names&release_forbidden))})
   continue
  if p.suffix.lower() in forbidden:violations.append({'file':str(p.relative_to(ROOT)),'reason':'participant/cache/key file type'})
  if p.is_symlink():violations.append({'file':str(p.relative_to(ROOT)),'reason':'unexpected symlink'})
  text=p.read_text(errors='replace')
  # The scanner's own regex definitions are expected; actual credentials are not.
  if p.resolve()!=Path(__file__).resolve():
   for pattern in patterns:
    if re.search(pattern,text):violations.append({'file':str(p.relative_to(ROOT)),'reason':'sensitive literal pattern'})
  if p.suffix=='.csv':
   with p.open(newline='') as f:rows=list(csv.DictReader(f))
   cols=set(rows[0]) if rows else set()
   if cols&protected:violations.append({'file':str(p.relative_to(ROOT)),'reason':'individual/linkage/outlier columns'})
   csvs.append({'file':str(p.relative_to(ROOT)),'rows':len(rows),'columns':sorted(cols)})
 report={'status':'pass' if not violations else 'fail','candidate_files':len(paths),'csv_tables':csvs,'violations':violations,'scope':'Literal/extension/key checks plus explicit aggregate review required; no private Git internals are read.'}
 print(json.dumps(report,indent=2));raise SystemExit(bool(violations))
if __name__=='__main__':main()
