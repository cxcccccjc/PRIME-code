"""Mixed RR and Gaussian window cache. Ledger support belongs to the internal service."""
import json, sqlite3
from pathlib import Path
from contextlib import contextmanager
from ledger import canonical_json, _validate_config, LedgerConfigurationError

class MixedWindowLedger:
    def __init__(self,path,policy):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.policy=policy
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''CREATE TABLE IF NOT EXISTS policy(value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS reports(worker TEXT, source TEXT, stage TEXT,
                binding TEXT NOT NULL, charge TEXT NOT NULL, report TEXT NOT NULL,
                PRIMARY KEY(worker,source,stage));''')
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT value FROM policy').fetchone()
            encoded=canonical_json(policy)
            if old and old[0]!=encoded:
                raise LedgerConfigurationError('Persistent RR/Gaussian policy cannot be reset')
            if not old:db.execute('INSERT INTO policy VALUES(?)',(encoded,))
            db.commit()

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=60,isolation_level=None)
        db.execute('PRAGMA synchronous=FULL')
        try:yield db
        finally:db.close()

    def release(self,worker,source,stage,binding,fn):
        if not worker or not source:raise ValueError('Trusted stable identities required')
        if stage not in ('RR','inference'):raise ValueError('Only the fixed two stages are supported')
        config=_validate_config(binding)
        if config['model']!=self.policy['model']:raise LedgerConfigurationError('Public model mismatch')
        if config['mechanism']!=self.policy[stage]:raise LedgerConfigurationError('Mechanism mismatch')
        if config.get('domain')!='whole-source-window':raise ValueError('Subwindow releases are not accepted')
        encoded=canonical_json(config);charge=canonical_json(self.policy[stage])
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                row=db.execute('SELECT binding,report FROM reports WHERE worker=? AND source=? AND stage=?',(worker,source,stage)).fetchone()
                if row:
                    if row[0]!=encoded:raise LedgerConfigurationError('A changed input or configuration needs another release; this window has already spent its stage allocation')
                    result=dict(report=json.loads(row[1]),cache_hit=True)
                else:
                    if stage=='inference' and not db.execute('SELECT 1 FROM reports WHERE worker=? AND source=? AND stage=?',(worker,source,'RR')).fetchone():
                        raise LedgerConfigurationError('Recruitment must be committed first')
                    report=canonical_json(fn())
                    db.execute('INSERT INTO reports VALUES(?,?,?,?,?,?)',(worker,source,stage,encoded,charge,report))
                    result=dict(report=json.loads(report),cache_hit=False)
                db.commit()
                return result
            except BaseException:
                db.rollback();raise

    def snapshot(self,worker,source):
        with self.connect() as db:
            stages=[r[0] for r in db.execute('SELECT stage FROM reports WHERE worker=? AND source=?',(worker,source))]
        return dict(stages=sorted(stages),rr_pure_charge=self.policy['RR']['g']*(self.policy['RR']['epsloc']+self.policy['RR']['epscost']) if 'RR' in stages else 0.,
            rho_inference=sum(self.policy['inference'][k] for k in ('rho_a','rho_b')) if 'inference' in stages else 0.,
            delta=self.policy['delta'])
