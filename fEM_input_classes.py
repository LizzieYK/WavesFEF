import numpy as np
from numpy import loadtxt,load,save
from WavesFEF_helpers import mp
from os.path import exists
from progressbar import *
from sys import exit
from scipy.signal import butter,filtfilt
from unwrapping import PhaseSpread
from wavelet_sans_cupy import wavelet # or from wavelet_with_cupy import wavelet

class fEM_stream:
    def __init__(self,param_file_suffixORparameters):
        if isinstance(param_file_suffixORparameters,str): 
            param_file_suffix = param_file_suffixORparameters
            self.p = self.load_params(param_file_suffix)
        else: 
            parameters = param_file_suffixORparameters
            self.p = self.copy_params(parameters)
        try: self.p.ta = self.find_triangles()
        except: print('Could not make triangles')
    def load_params(self,param_file_suffix):
        print(exists(param_file_suffix+'_params.py'))
        params = __import__(param_file_suffix+'_params')
        params.nSubjects = len(params.sub_strings)
        params.nConditions = len(params.cond_strings) #number of separate analyses by groups of conditions
        params.nFrequencies = len(params.freqs)
        print('Loading basis functions from', params.fb)
        params.labels = open(params.fb).readline().strip().replace("'","").replace('"','').split(',')
        basisf = loadtxt(params.fb,skiprows=1,usecols=range(0,params.nSensors),delimiter=',')
        params.nSensors = basisf.shape[1]
        print('basisf shape', basisf.shape)
        params.ld = basisf.T
        try:
            edgelist = (loadtxt(params.el,delimiter=',')).astype(int)
            print('Reading in the edge coordinates from', params.el)
            print('edgelist shape',edgelist.shape)
            params.nEdges = len(edgelist)
            params.ev = edgelist
        except:
            print('No edgelist file')
            params.ev = None
        #------------------#
        return params
    def copy_params(self,parameters):
        params = parameters
        print('Loading basis functions from', params.fb)
        params.labels = open(params.fb).readline().strip().replace("'","").replace('"','').split(',')
        basisf = loadtxt(params.fb,skiprows=1,usecols=range(0,params.nSensors),delimiter=',')
        params.nSensors = basisf.shape[1]
        print('basisf shape', basisf.shape)
        params.ld = basisf.T
        try:
            edgelist = (loadtxt(params.el,delimiter=',')).astype(int)
            print('Reading in the edge coordinates from', params.el)
            print('edgelist shape',edgelist.shape)
            params.nEdges = len(edgelist)
            params.ev = edgelist
        except:
            print('No edgelist file')
            params.ev = None
        #------------------#
        return params
    def open_restingTS(self,subj,condstr,size_prefix='TS'):
        #read in the time-series file
        if size_prefix=='TS': Fname = self.p.data_path+self.p.ts_prefix+self.p.sub_strings[subj]+condstr+self.p.ts_suffix
        elif size_prefix=='LTS': Fname = self.p.data_path+self.p.lts_prefix+self.p.sub_strings[subj]+condstr+self.p.lts_suffix
        print("-----------------------------------------")
        print("Looking for ",Fname)
        if exists(Fname+'.dat'):
            print('Reading file:', Fname+'.dat')
            data2_ts = np.fromfile(Fname+'.dat').reshape(-1,self.p.nSensors)
            data2_ts[np.isnan(data2_ts)] = 0.0
            data2_ts[:,:] = data2_ts - data2_ts.mean(1)[:,np.newaxis] #take away DC
            exec(mp('data2_ts'))
            print(data2_ts[:,:].min())
            print(data2_ts[:,:].max())
            self.data_TS = data2_ts
        elif exists(Fname+'.npy'):
            print('Reading file:', Fname+'.npy')
            data2_ts = np.load(Fname+'.npy').reshape(-1,self.p.nSensors)
            data2_ts[np.isnan(data2_ts)] = 0.0
            data2_ts[:,:] = data2_ts - data2_ts.mean(1)[:,np.newaxis] #take away DC
            exec(mp('data2_ts'))
            print(data2_ts[:,:].min())
            print(data2_ts[:,:].max())
            self.data_TS = data2_ts            
        elif exists(Fname+'.pkl'):
            print('Reading file:', Fname+'.pkl')
            datalist_cts = load_pkl(self.p.data_path,self.p.ts_prefix+self.p.sub_strings[subj]+condstr+self.p.ts_suffix)
            print('Length datalist',len(datalist_cts))
            self.datalist_CTS = datalist_cts
        else:
            print('Cannot find file:', Fname)
            exit(0)
        self.p.subj = subj
        self.p.cond_tag = condstr
        self.p.datafilename = Fname
    def break_restingTS(self,nTrials):  #breaks the continuous stream into nTrials
        data2_ts = np.copy(self.data_TS)
        lost = data2_ts.shape[0] - (data2_ts.shape[0]//nTrials)*nTrials
        print('Lost',lost,'samples off the end by breaking',data2_ts.shape[0],'samples into',nTrials,'trials')
        if lost>0: data2_ts = data2_ts[:-lost,:]
        self.data_CTS = data2_ts.reshape(nTrials,-1,data2_ts.shape[-1])
        self.p.nTrials = nTrials
        self.p.CTSamples = self.data_CTS.shape[1]
        self.p.CTSTimes = (np.arange(data2_ts.shape[0])*self.p.tdel).reshape(nTrials,-1)
    def expandTS(self,factor):
        self.data_CTS = np.concatenate([self.data_CTS]*factor,axis=0).transpose(1,0,2).reshape(factor,self.p.TSSamples,self.p.nSensors)
        self.p.nTrials = factor
        print('Expanding by factor of',factor,end=' ')
        exec(mp('self.data_CTS'))
    def open_eventList(self,subj,index_of_condlist):
        TSlist = []
        sumTrials = 0
        cond_tag = ''
        if type(self.p.cond_strings[index_of_condlist])!=list: do_conds = [self.p.cond_strings[index_of_condlist]]
        else: do_conds = self.p.cond_strings[index_of_condlist]
        for c in range(len(do_conds)):
            TS,nTrials = self.open_eventTS(subj,do_conds[c])
            TSlist += [TS]
            sumTrials += nTrials
            cond_tag += do_conds[c]
        self.data_CTS = np.concatenate(TSlist,axis=0)
        self.p.nTrials = sumTrials
        self.p.cond_tag = cond_tag
    def open_eventTS(self,subj,cond_string,size_prefix='TS'):
        #read in the time-series file
        if size_prefix=='TS': Fname = self.p.data_path+self.p.ts_prefix+self.p.sub_strings[subj]+cond_string+self.p.ts_suffix
        elif size_prefix=='LTS': Fname = self.p.data_path+self.p.lts_prefix+self.p.sub_strings[subj]+cond_string+self.p.lts_suffix
        print("-----------------------------------------")
        print("Looking for ",Fname)
        if exists(Fname+'.dat'):
            print('Reading file:', Fname+'.dat')
            if size_prefix=='TS': data3_ts = np.fromfile(Fname+'.dat').reshape(-1,self.p.TSSamples,self.p.nSensors)
            elif size_prefix=='LTS': data3_ts = np.fromfile(Fname+'.dat').reshape(-1,self.p.LTSSamples,self.p.nSensors)
        elif exists(Fname+'.npy'):
            print('Reading file:', Fname+'.npy')
            if size_prefix=='TS': data3_ts = np.load(Fname+'.npy').reshape(-1,self.p.TSSamples,self.p.nSensors)
            elif size_prefix=='LTS': data3_ts = np.load(Fname+'.npy').reshape(-1,self.p.LTSSamples,self.p.nSensors)
        else:
            print('Cannot find file:', Fname)
            exit(0)
        data3_ts[np.isnan(data3_ts)] = 0.0
        data3_ts[:,:] = data3_ts - data3_ts.mean(1)[:,np.newaxis]
        exec(mp('data3_ts'))
        print(data3_ts[:,:].min())
        print(data3_ts[:,:].max())
        self.p.nTrials = data3_ts.shape[0]
        self.p.subj = subj
        self.p.nSensors = self.p.nSensors #assumes nSensors is the same across conditions
        self.data_CTS = data3_ts
        self.p.CTSamples = self.data_CTS.shape[1]
        self.p.CTSTimes = np.tile((np.arange(data3_ts.shape[1])*self.p.tdel),data3_ts.shape[0]).reshape(self.p.nTrials,-1)
        exec(mp('self.p.CTSTimes'))
        self.p.subj = subj
        self.p.cond_tag = cond_string
        self.p.datafilename = Fname
    def butter_bandpass(self,lowcut,highcut,fs,order=2):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        cts = self.data_CTS
        y = filtfilt(b,a,cts,axis=1)
        exec(mp('y'))
        return y
    def find_triangles(self):
        print('Collating triangles')
        triangles = []
        for e in range(self.p.nSensors):
            for edge1 in self.p.ev:
                if edge1[0]==e or edge1[1]==e:
                    other = edge1[np.where(edge1!=e)]
                    for edge2 in self.p.ev:
                        if edge2[0]==other or edge2[1]==other:
                            if edge2[np.where(edge2!=other)]!=e:
                                third = edge2[np.where(edge2!=other)]
                                for edge3 in self.p.ev:
                                    if edge3[0]==third or edge3[1]==third:
                                        if edge3[np.where(edge3!=third)]==e:
                                            addthis = True
                                            for tri in triangles:
                                                if set(tri)==set([e,other[0],third[0]]):
                                                    addthis = False
                                            if addthis==True:
                                                triangles+=[[e,other[0],third[0]]]
        tangle = np.array(triangles)
        triangles = np.array(triangles)
        basisf = self.p.ld.T
        normal_to_plane = np.cross((basisf[:,triangles[:,0]]-basisf[:,triangles[:,1]]).T,(basisf[:,triangles[:,0]]-basisf[:,triangles[:,2]]).T)
        for t in range(triangles.shape[0]):
            tria = tangle[t]
            p = basisf[:,tria].mean(1)
            new_radius = np.sqrt(((p-normal_to_plane[t])**2).sum(0))
            #print(new_radius)
            if new_radius < np.sqrt((p**2).sum(0)):
                swap = triangles[t,0]
                triangles[t,0] = triangles[t,1]
                triangles[t,1] = swap
        return triangles

class Wavelet:
    def __init__(self, data_object):
        self.p = data_object.p
        try: 
            print('Downsampling phase, logpower by factor of',self.p.downsample) #only if downsample has been set
            self.p.downsample_text = '_downsample%d'%self.p.downsample
        except: 
            self.p.downsample = 1
            print('No downsamapling of phase, logpower')
            self.p.downsample_text = '_downsample1'
        #half a cycle at min frequency times by number of cycles in wavelet
        self.p.PH_unpad_at_minf = int(self.p.N_cycles*500.0/(self.p.freqs[0]*self.p.tdel))
        self.p.undownsampledPHSamples = self.p.CTSamples - 2*self.p.PH_unpad_at_minf
        self.p.PHSamples = np.zeros((self.p.undownsampledPHSamples),bool)[::self.p.downsample].shape[0] #simulate correct dimension size
        print('PHSamples',self.p.PHSamples,'undownsampledPHSamples',self.p.undownsampledPHSamples)
        PHIndexes = np.arange(self.p.PH_unpad_at_minf,self.p.undownsampledPHSamples+self.p.PH_unpad_at_minf)
        self.p.PHTimes = (np.around(self.p.tdel*PHIndexes*1000000)/1000000)[::self.p.downsample]
        #self.p.npHTimes = (np.arange(self.data_CTS.shape[0]*self.data_CTS.shape[1])*self.p.tdel).reshape(self.data_CTS.shape[0],self.data_CTS.shape[1])[:,self.p.PH_unpad_at_minf:-self.p.PH_unpad_at_minf]
        try:
            self.data_CTS = data_object.data_CTS
        except:
            print("Couldn't find data_CTS, using datalist_CTS instead")
            self.data_CTS = data_object.datalist_CTS
    def wavelet_over_f(self,do_frequency='all',list_of_segments=False,save_wavelet=True,new_wavelet=False):
        phi_over_f = []
        lpow_over_f = []
        if do_frequency=='all': f_range = range(len(self.p.freqs))
        else: f_range = range(do_frequency,do_frequency+1) #do_frequency should be a integer from 0 to nFrequencies-1
        if list_of_segments==False:
            for f in f_range:
                print('Checking for phase and power files for experiment',self.p.experiment,'subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                PHname = "%s%s%.4f_%s%s_%dtrials_%.4fminf%s%s" %(self.p.data_path,self.p.ph_prefix,self.p.freqs[f],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nTrials,self.p.freqs[0],self.p.ph_suffix,self.p.downsample_text)
                LPname = "%s%s%.4f_%s%s_%dtrials_%.4fminf%s%s" %(self.p.data_path,self.p.lp_prefix,self.p.freqs[f],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nTrials,self.p.freqs[0],self.p.lp_suffix,self.p.downsample_text)
                print('Looking for',PHname,LPname)
                if new_wavelet is False and exists(PHname+'.dat') and exists(LPname+'.dat'):
                    print('Reading in phase file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    phase_CTS = np.fromfile(PHname+'.dat').reshape(-1,self.p.PHSamples,self.p.nSensors)
                    print(phase_CTS.min(),phase_CTS.max(),end=' ');exec(mp('phase_CTS'))
                    print('Reading in power file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    logpower_CTS = np.fromfile(LPname+'.dat').reshape(-1,self.p.PHSamples,self.p.nSensors)
                    print(logpower_CTS.min(),logpower_CTS.max(),end=' ');exec(mp('logpower_CTS'))
                if new_wavelet is False and exists(PHname+'.npy') and exists(LPname+'.npy'):
                    print('Reading in phase file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    phase_CTS = np.load(PHname+'.npy').reshape(-1,self.p.PHSamples,self.p.nSensors)
                    print(phase_CTS.min(),phase_CTS.max(),end=' ');exec(mp('phase_CTS'))
                    print('Reading in power file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    logpower_CTS = np.load(LPname+'.npy').reshape(-1,self.p.PHSamples,self.p.nSensors)
                    print(logpower_CTS.min(),logpower_CTS.max(),end=' ');exec(mp('logpower_CTS'))
                else:
                    print('Calculating wavelets for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    phase_CTS,logpower_CTS = self.make_wavelet_CTS(f)
                    phase_CTS = phase_CTS[:,::self.p.downsample,:]
                    logpower_CTS = logpower_CTS[:,::self.p.downsample,:]
                    exec(mp('phase_CTS'))
                    exec(mp('logpower_CTS'))
                    if save_wavelet:
                        print('Writing to',PHname+'.npy',end = ' ')
                        save(PHname+'.npy',phase_CTS)
                        print('Writing to',LPname+'.npy',end = ' ')
                        save(LPname+'.npy',logpower_CTS)
                phi_over_f += [np.exp(1j*phase_CTS)]
                lpow_over_f += [logpower_CTS]
            phi_over_f = np.array(phi_over_f)
            lpow_over_f = np.array(lpow_over_f)
        else:
            for f in f_range:
                self.p.nSegments = len(self.data_CTS)
                print('Checking for phase and power files for experiment',self.p.experiment,'subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                PHname = "%s%.4f_%s%s_%dsegments_%.4fminf%s%s" %(self.p.ph_prefix,self.p.freqs[f],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nSegments,self.p.freqs[0],self.p.ph_suffix,self.p.downsample_text)
                LPname = "%s%.4f_%s%s_%dsegments_%.4fminf%s%s" %(self.p.lp_prefix,self.p.freqs[f],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nSegments,self.p.freqs[0],self.p.lp_suffix,self.p.downsample_text)
                print('Looking for',PHname,LPname)
                if new_wavelet is False and exists(self.p.data_path+PHname+'.pkl') and exists(self.p.data_path+LPname+'.pkl'):
                    print('Reading in phase file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    phaselist_CTS = load_pkl(self.p.data_path,PHname)
                    print('len(phaselist_CTS)',len(phaselist_CTS))
                    philist_CTS = []
                    for phaselist_TS in phaselist_CTS:
                        philist_CTS += [np.exp(1j*phaselist_TS)]
                    print('len(philist_CTS)',len(philist_CTS))
                    print('Reading in power file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    logpowerlist_CTS = load_pkl(self.p.data_path,LPname)
                    print('len(logpowerlist_CTS)',len(logpowerlist_CTS))
                else:
                    print('Calculating wavelets for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[f],'Hz')
                    phaselist_CTS = []
                    philist_CTS = []
                    logpowerlist_CTS = []
                    for c,data_TS in enumerate(self.data_CTS):
                        self.data_CTS = [data_TS] #add an outer list instead of newaxis
                        self.p.CTSamples = data_TS.shape[0]
                        self.p.undownsampledPHSamples = self.p.CTSamples - 2*self.p.PH_unpad_at_minf
                        self.p.PHSamples = np.zeros((self.p.undownsampledPHSamples),bool)[::self.p.downsample].shape[0] #simulate correct dimension size
                        print('PHSamples',self.p.PHSamples,'undownsampledPHSamples',self.p.undownsampledPHSamples)
                        phase_OTS,logpower_OTS = self.make_wavelet_CTS(f)
                        phase_OTS = phase_OTS[:,::self.p.downsample,:]
                        logpower_OTS = logpower_OTS[:,::self.p.downsample,:]
                        phaselist_CTS += [phase_OTS[0]]
                        philist_CTS += [np.exp(1j*phase_OTS[0])]
                        logpowerlist_CTS += [logpower_OTS[0]]
                        del self.data_CTS #temporarily made
                    print('Writing to',self.p.data_path+PHname+'.pkl')
                    save_pkl(self.p.data_path,phaselist_CTS,PHname)
                    print('len(phaselist_CTS)',len(phaselist_CTS))
                    del phaselist_CTS
                    print('Writing to',self.p.data_path+LPname+'.pkl')
                    save_pkl(self.p.data_path,logpowerlist_CTS,LPname)
                    print('len(logpowerlist_CTS)',len(logpowerlist_CTS))
                phi_over_f += [philist_CTS]
                lpow_over_f += [logpowerlist_CTS]
        return phi_over_f,lpow_over_f #FCTS
    def spatial_unwrap_over_f(self,phi_over_f,do_frequency='all',list_of_segments=False): #if do_frequency=index, will just save the UP as this indexes frequency
        uphase_over_f = []
        if list_of_segments==False:
            #phi_over_f might be a list
            for f in range(len(phi_over_f)): #if do_frequency!='all', be one frequency
                if do_frequency=='all': fr = f
                else: fr = do_frequency
                print('Checking for unwrapped phase files for experiment',self.p.experiment,'subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                UPname = "%s%s%.4f_%s%s_%dtrials_%.4fminf%s%s" %(self.p.data_path,self.p.up_prefix,self.p.freqs[fr],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nTrials,self.p.freqs[0],self.p.up_suffix,self.p.downsample_text)
                if exists(UPname+'.dat'):
                    print('Reading in spatially unwrapped file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                    uphase_CTS = np.fromfile(UPname+'.dat').reshape(-1,self.p.PHSamples,self.p.nSensors)
                    print(uphase_CTS.min(),uphase_CTS.max(),end=' ');exec(mp('uphase_CTS'))
                if exists(UPname+'.npy'):
                    print('Reading in spatially unwrapped file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                    uphase_CTS = np.load(UPname+'.npy').reshape(-1,self.p.PHSamples,self.p.nSensors)
                    print(uphase_CTS.min(),uphase_CTS.max(),end=' ');exec(mp('uphase_CTS'))
                else:
                    print('Calculating spatial unwrapping for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                    if do_frequency=='all': uphase_CTS = self.phase_unwrap(phi_over_f[fr])
                    elif phi_over_f.shape[0]==1: uphase_CTS = self.phase_unwrap(phi_over_f[0]) #assumes will only be one frequency in the file
                    else: 
                        uphase_CTS = None
                        print('Mismatch between specificied frequency and number of frequencies in phi_over_f')
                    print('Writing to',UPname,end = ' ')
                    exec(mp('uphase_CTS'))
                    np.save(UPname+'.npy',uphase_CTS)
                uphase_over_f += [uphase_CTS]
            uphase_over_f = np.array(uphase_over_f)
        else:
            #phi_over_f might be a list
            for f in range(len(phi_over_f)): #if do_frequency!='all', be one frequency
                if do_frequency=='all': fr = f
                else: fr = do_frequency
                self.p.nSegments = len(phi_over_f[fr])
                print('Checking for unwrapped phase files for experiment',self.p.experiment,'subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                UPname = "%s%.4f_%s%s_%dsegments_%.4fminf%s%s" %(self.p.up_prefix,self.p.freqs[fr],self.p.sub_strings[self.p.subj],self.p.cond_tag,self.p.nSegments,self.p.freqs[0],self.p.up_suffix,self.p.downsample_text)
                if exists(self.p.data_path+UPname+'.pkl'):
                    print('Reading in spatially unwrapped file for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                    uphaselist_CTS = load_pkl(self.p.data_path,UPname)
                else:
                    print('Calculating spatial unwrapping for subject',self.p.sub_strings[self.p.subj],'condition',self.p.cond_tag,'frequency',self.p.freqs[fr],'Hz')
                    uphaselist_CTS = []
                    for c,phi_ts in enumerate(phi_over_f[fr]):
                        uphase_OTS = self.phase_unwrap(phi_ts[np.newaxis])
                        uphaselist_CTS += [uphase_OTS[0]]
                    print('Writing to',self.p.data_path+UPname+'.pkl')
                    save_pkl(self.p.data_path,uphaselist_CTS,UPname)
                uphase_over_f += [uphaselist_CTS]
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
        for s in range(self.p.undownsampledPHSamples):
            #make a list of all data samples that are used in calculating each phase estimate
            #f_indexes belong to LTSSamples, so we move to the correct sample within TSfile, then pad
            padded_range = range(s+PH_pad_at_f,s+PH_pad_at_f+fi_range)
            f_indexes += padded_range
        lpower = []
        phase = []
        nEpochs = len(self.data_CTS) #self.data_CTS should always exist
        epoch_string = 'segment'
        for e in progressbar(range(nEpochs), "Doing %s:"%epoch_string, nEpochs):
            lpower_sw = []
            phase_sw = []
            stream_TS = self.data_CTS[e]
            lpower_sw,phase_sw = wavelet(stream_TS,f_indexes,self.p.nSensors,self.p.undownsampledPHSamples,fi_range,self.p.N_cycles,W)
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
