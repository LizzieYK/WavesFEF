import numpy as np

class Wavelet:
    def __init__(self, data_object):
        self.source = data_object.data_CTS
        self.p = data_object.p
        #half a cycle at min frequency times by number of cycles in wavelet
        self.p.PH_unpad_at_minf = int(self.p.N_cycles*500.0/(self.p.freqs[0]*self.p.tdel))
        self.p.PHSamples = self.p.CTSamples - 2*self.p.PH_unpad_at_minf
        try: self.p.LPHSamples = self.p.LCTSamples - 2*self.p.PH_unpad_at_minf
        except: pass
        PHIndexes = np.arange(self.p.PH_unpad_at_minf,self.p.PHSamples+self.p.PH_unpad_at_minf)
        self.p.PHTimes = np.around(self.p.tdel*PHIndexes*1000000)/1000000
        self.p.npHTimes = (np.arange(self.source.shape[0]*self.source.shape[1])*self.p.tdel).reshape(self.source.shape[0],self.source.shape[1])[:,self.p.PH_unpad_at_minf:-self.p.PH_unpad_at_minf]
    def wavelet_over_f(self,do_frequency='all'):
        phi_over_f = []
        lpow_over_f = []
        if do_frequency=='all': f_range = range(len(self.p.freqs))
        else: f_range = range(do_frequency,do_frequency+1) #do_frequency should be a integer from 0 to nFrequencies-1
        fnum = 0
        for f in f_range:
            print('Checking for phase and power files for experiment',self.p.experiment,'subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
            PHname = "%s%s%.4f_%s%s_%dtrials_%.4fminf%s" %(self.p.data_path,self.p.ph_prefix,self.p.freqs[f],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nTrials,self.p.freqs[0],self.p.ph_suffix)
            LPname = "%s%s%.4f_%s%s_%dtrials_%.4fminf%s" %(self.p.data_path,self.p.lp_prefix,self.p.freqs[f],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nTrials,self.p.freqs[0],self.p.lp_suffix)
            if (exists(PHname+'.npy') and exists(LPname+'.npy')) or (exists(PHname+'.dat') and exists(LPname+'.dat')):
                print('Reading in phase file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                try: phase_CTS = np.load(PHname+'.npy').reshape(-1,self.p.PHSamples,self.p.nSensors)
                except: phase_CTS = np.fromfile(PHname+'.dat').reshape(-1,self.p.PHSamples,self.p.nSensors)
                print(phase_CTS.min(),phase_CTS.max(),end=' ');eval(mp('phase_CTS'))
                print('Reading in power file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                try: logpower_CTS = np.load(LPname+'.npy').reshape(-1,self.p.PHSamples,self.p.nSensors)
                except: logpower_CTS = np.fromfile(LPname+'.dat').reshape(-1,self.p.PHSamples,self.p.nSensors)
                print(logpower_CTS.min(),logpower_CTS.max(),end=' ');eval(mp('logpower_CTS'))
            else:
                print('Calculating wavelets for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                phase_CTS,logpower_CTS = self.make_wavelet_CTS(f)
                print('Writing to',PHname,end = ' ')
                eval(mp('phase_CTS'))
                np.save(PHname+'.npy',phase_CTS)
                print('Writing to',LPname,end = ' ')
                eval(mp('logpower_CTS'))
                np.save(LPname+'.npy',logpower_CTS)
            if fnum==0:
                phi_over_f = np.zeros((len(f_range),phase_CTS.shape[0],phase_CTS.shape[1],phase_CTS.shape[2]),complex)
                lpow_over_f = np.zeros((len(f_range),logpower_CTS.shape[0],logpower_CTS.shape[1],logpower_CTS.shape[2]),float)
            phi_over_f[fnum] = np.exp(1j*phase_CTS)
            lpow_over_f[fnum] = logpower_CTS
            fnum += 1
        return phi_over_f,lpow_over_f #FCTS
    def spatial_unwrap_over_f(self,phi_over_f,do_frequency='all'): #if do_frequency=index, will just save the UP as this indexes frequency
        uphase_over_f = []
        for f in range(phi_over_f.shape[0]): #if do_frequency!='all', be one frequency
            if do_frequency=='all': fr = f
            else: fr = do_frequency
            print('Checking for unwrapped phase files for experiment',self.p.experiment,'subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
            UPname = "%s%s%.4f_%s%s_%dtrials_%.4fminf%s" %(self.p.data_path,self.p.up_prefix,self.p.freqs[fr],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nTrials,self.p.freqs[0],self.p.up_suffix)
            if exists(UPname+'.npy') or exists(UPname+'.dat'):
                print('Reading in spatially unwrapped file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                try: uphase_CTS = np.load(UPname+'.npy').reshape(-1,self.p.PHSamples,self.p.nSensors)
                except: uphase_CTS = np.fromfile(UPname+'.dat').reshape(-1,self.p.PHSamples,self.p.nSensors)
                print(uphase_CTS.min(),uphase_CTS.max(),end=' ');eval(mp('uphase_CTS'))
            else:
                print('Calculating spatial unwrapping for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                uphase_CTS = self.phase_unwrap(phi_over_f[f])
                print('Writing to',UPname,end = ' ')
                eval(mp('uphase_CTS'))
                np.save(UPname+'.npy',uphase_CTS)
            uphase_over_f += [uphase_CTS]
        uphase_over_f = np.array(uphase_over_f)
        return uphase_over_f #FCTS
    def phase_unwrap(self,phi):
        #assumes phi (and hence edges) are spatially contiguous
        uphase = np.zeros(phi.shape,float)
        edges = np.array(self.p.ev)
        #expects radians, outputs range 0 to 1
        unit_period = np.angle(phi)/(2.0*np.pi)
        for l in range(phi.shape[0]):
            print('.',end='')
            for s in range(phi.shape[1]):
                #assumes angles are given in unit cycles
                RPmax,max_delta,uphase[l,s,:] = PhaseSpread(unit_period[l,s,:],edges)
        print()
        #unit cycles
        return uphase
    def make_wavelet_CTS(self,f): #times,sensors for resting state data
        #one cycle at this frequency times by number of cycles in wavelet
        fi_range = int(self.p.N_cycles*1000.0/(self.p.freqs[f]*self.p.tdel))
        #half the wavlet cycles at lowest frequency minus half the wavelet cycles at this frequency
        PH_pad_at_f =  self.p.PH_unpad_at_minf - int(self.p.N_cycles*500.0/(self.p.freqs[f]*self.p.tdel)) #zero padding at min frequency
        W = np.array(self.hamming(fi_range))
        f_indexes = []
        #how many sets of indexes to make? one for each sample in phase
        for s in range(self.p.PHSamples):
            #make a list of all data samples that are used in calculating each phase estimate
            #f_indexes belong to LTSSamples, so we move to the correct sample within TSfile, then pad
            padded_range = range(s+PH_pad_at_f,s+PH_pad_at_f+fi_range)
            f_indexes += padded_range
        streamCTS = np.array(self.source)
        lpower = []
        phase = []
        for l in progressbar(range(self.p.nTrials), "Doing trial:", self.p.nTrials):
            lpower_sw = []
            phase_sw = []
            streamTS = streamCTS[l,:,:]
            lpower_sw,phase_sw = wavelet(streamTS,f_indexes,self.p.nSensors,self.p.PHSamples,fi_range,self.p.N_cycles,W)
            lpower += [lpower_sw]
            phase += [phase_sw]
        return np.array(phase),np.array(lpower) #CTS
    def gaus(self,x,a,x0,sigma):
        return a*np.exp(-(x-x0)**2/(2*sigma**2))
    def hamming(self,x):
        from scipy.optimize import curve_fit
        if type(x) is int:
            n = x
            x = np.arange(n)
        else:
            n = len(x)
        hann = 0.5*(1.0 - np.cos(2*np.pi*x/(n-1)))
        mean = sum(x*hann)/n
        sigma = np.sqrt(sum(hann*(x-mean)**2)/n)
        popt,pcov = curve_fit(self.gaus,x,hann,p0=[1,mean,sigma])
        G = self.gaus(x,*popt)
        return G


def wavelet(streamTS,f_indexes,nSensors,PHSamples,fi_range,N_cycles,W):
    streamTS = cp.asarray(streamTS)
    f_indexes = cp.asarray(f_indexes)
    W = cp.asarray(W)
    lpower_sw = cp.zeros((PHSamples,nSensors),float)
    phase_sw = cp.zeros((PHSamples,nSensors),float)
    for s in range(nSensors):
        streamTW = streamTS[f_indexes,s].reshape(PHSamples,fi_range) #tw
        base = streamTW.mean(1) #over w
        streamTW = streamTW - base[:,cp.newaxis]
        t_f = 2.0*cp.pi*N_cycles*cp.arange(fi_range)/fi_range
        t_phi = cp.exp(1j*(t_f)) * W
        f_com = streamTW * t_phi[cp.newaxis,:]
        fourier = f_com.sum(1) #over w
        lpower_sw[:,s] =  cp.log10(cp.absolute(fourier))
        phase_sw[:,s] = cp.angle(fourier)
    return cp.asnumpy(lpower_sw),cp.asnumpy(phase_sw)