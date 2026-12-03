"""Decision-causal, in-memory playback; costs and simulated arrival times are separate."""
from pathlib import Path
from time import perf_counter_ns, sleep
import argparse
import json
import platform

import numpy as np
from scipy import linalg, signal
from threadpoolctl import threadpool_limits

from evaluate import (BP, FS, HEAD, LABELS, LENGTH, METHODS, OFFSETS, ROOT, SCALP,
                      SPEEDS, WINDOW, band, ica_channels, make_references, paths,
                      read_source, save_csv)
from stable_rls import lag_differences, rls_residual, tap_basis

PACKET=25


class Adaptive:
    """Carry the square-root information matrix and tap history across packets."""
    def __init__(self):
        self.history=np.zeros((15,6))
        self.factor=np.column_stack((.1*tap_basis(),np.zeros((96,32))))

    def feed(self,y,x):
        n=len(y)
        padded=np.vstack((self.history,x))
        self.history=padded[-15:]
        z=lag_differences(padded,0,n)
        prior=self.factor*.999**(n/2)
        w=.999**(np.arange(n-1,-1,-1)/2)
        wx=z*w[:,None]
        wy=y*w[:,None]
        u=linalg.solve_triangular(prior[:,:96].T,wx.T,lower=True).T
        lower=linalg.cholesky(np.eye(n)+u@u.T,lower=True)
        innov=linalg.solve_triangular(lower,wy-u@prior[:,96:],lower=True)
        self.factor=linalg.qr(np.vstack((prior,np.column_stack((wx,wy)))),mode="r")[0][:96]
        return innov*(np.diag(lower)/w)[:,None]


class Stream:
    def __init__(self,method,ica):
        self.method=method
        self.ica=ica
        self.sos=BP if method=="bp" else band(.5)
        self.n_imu=6 if method in ("ols","rls") else 0
        self.state=np.zeros((len(self.sos),2,32+self.n_imu))
        self.filtered=None
        self.adaptive=Adaptive() if method=="rls" else None
        self.refs=make_references()
        self.bank=[band(lo) for lo in (4,8,12,16,20)]

    def feed(self,eeg,imu,start,stop,imu_anchor):
        block=eeg[start:stop]
        if self.n_imu:
            # Zero-order hold at the latest nominally available IMU timestamp.
            indices=imu_anchor+(np.arange(start,stop)*128)//FS
            block=np.column_stack((block,imu[indices]))
        data,self.state=signal.sosfilt(self.sos,block,axis=0,zi=self.state)
        if self.method=="rls":
            data=self.adaptive.feed(data[:,:32],data[:,32:])
        elif self.method=="fastica":
            model,keep=self.ica
            data=(data-model.mean_)@model.components_[keep].T
        self.filtered=data if self.filtered is None else np.vstack((self.filtered,data))[-WINDOW:]

    def predict(self):
        y=self.filtered
        assert len(y)==WINDOW
        if self.method=="ols":
            x=y[:,32:]
            y=y[:,:32]-x@linalg.lstsq(x,y[:,:32])[0]
        if y.shape[1]==0:
            return 0
        scores=np.zeros(3)
        for j,sos in enumerate(self.bank,1):
            filtered=signal.sosfilt(sos,y,axis=0)
            basis=linalg.orth(filtered-filtered.mean(axis=0))
            for k,ref in enumerate(self.refs):
                scores[k]+=(j**-1.25+.25)*linalg.svdvals(basis.T@ref)[0]**2
        return int(LABELS[np.argmax(scores)])


def playback(session,subject,methods,paced=False):
    directory,_=paths(session,subject)
    eeg,em,_=read_source(directory,"eeg",SCALP,FS)
    imu,im,_=read_source(directory,"imu",HEAD,128)
    assert np.array_equal(em[:,1],im[:,1])
    eeg=eeg[em[0,0]:]
    onsets=em[:,0]-em[0,0]
    anchor=im[0,0]
    end=int(onsets[7]+LENGTH)
    tick=perf_counter_ns()
    fit_data=signal.sosfilt(band(.5),eeg[:end],axis=0)
    model,keep,qa=ica_channels(fit_data,calibration=True)
    calibration_ms=(perf_counter_ns()-tick)/1e6
    qa.update(session=session,subject=subject,calibration_ms=calibration_ms,calibration_span_s=end/FS)
    decisions={int(onset+offset+WINDOW):(i+1,int(em[i,1]),offset==0)
               for i,onset in enumerate(onsets) if i>=8 and (not paced or i<10) for offset in OFFSETS}
    rows=[]
    for method in methods:
        stream=Stream(method,(model,keep))
        available_ms=0.
        origin_ns=None
        for start in range(0,max(decisions),PACKET):
            stop=start+PACKET
            at=next((cut for cut in range(start+1,stop+1) if cut in decisions),None)
            arrival=1000*stop/FS
            if paced and stop>=onsets[8]:
                if origin_ns is None:
                    origin_ns=perf_counter_ns()-int(start*1e9/FS)
                due=origin_ns+int(stop*1e9/FS)
                remaining=(due-perf_counter_ns())/1e9
                if remaining>0:
                    sleep(remaining)
            # Playback runs faster than wall time. Simulate a single device queue
            # using measured packet service times and nominal packet arrivals.
            service_start=max(arrival,available_ms)
            begin=perf_counter_ns()
            stream.feed(eeg,imu,start,at or stop,anchor)
            if at is not None:
                pred=stream.predict()
                output_ns=perf_counter_ns()
                elapsed=(output_ns-begin)/1e6
                packet_wait=(stop-at)*1000/FS
                backlog=service_start-arrival
                trial,target,first=decisions[at]
                if paced:
                    emit=(output_ns-origin_ns)/1e6
                    backlog=(begin-origin_ns)/1e6-arrival
                else:
                    emit=service_start+elapsed
                rows.append(dict(session=session,subject=subject,method=method,trial=trial,
                                 window_end_sample=at,target=target,prediction=pred,
                                 stimulus_onset_ms=float(onsets[trial-1])*1000/FS,
                                 window_end_ms=at*1000/FS,packet_due_ms=arrival,
                                 packet_service_start_ms=arrival+backlog,
                                 first=int(first),service_ms=elapsed,packet_wait_ms=packet_wait,
                                 backlog_ms=backlog,after_window_ms=elapsed+packet_wait+backlog,
                                 output_ms=emit))
                if at<stop:
                    stream.feed(eeg,imu,at,stop,anchor)
            available_ms=service_start+(perf_counter_ns()-begin)/1e6
    return rows,qa


def self_test():
    rng=np.random.default_rng(20261120)
    y=rng.normal(size=(537,32))
    x=rng.normal(size=(537,6))
    expected=rls_residual(y,x)
    state=Adaptive()
    test=np.concatenate([state.feed(y[i:i+25],x[i:i+25]) for i in range(0,len(y),25)])
    assert np.allclose(test,expected,atol=2e-6,rtol=1e-7)
    # Changing samples beyond the decision cannot alter its window or output.
    for method in ("fbcca","bp","ols","rls"):
        eeg=rng.normal(size=(800,32)); imu=rng.normal(size=(210,6))
        def prefix():
            stream=Stream(method,None)
            for i in range(0,750,25):
                stream.feed(eeg,imu,i,i+25,0)
            return stream.filtered.copy(),stream.predict()
        a,p=prefix()
        eeg[750:]*=-71
        imu[192:]*=313
        b,q=prefix()
        assert np.array_equal(a,b) and p==q


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--paced",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        self_test()
        if not args.check:
            result=[]; settings=[]
            sessions=["ses-05"] if args.paced else SPEEDS
            for i,session in enumerate(sessions):
                methods=METHODS[i:]+METHODS[:i]
                data,info=playback(session,"sub-01",methods,args.paced)
                result.extend(data); settings.append(info)
                print(session,len(data),flush=True)
            name="paced" if args.paced else "replay"
            save_csv(ROOT/(name+"_decisions.csv"),result)
            (ROOT/(name+"_calibration.json")).write_text(json.dumps(settings,indent=2))
