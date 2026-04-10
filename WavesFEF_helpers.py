# helper functions for WavesFEF_TMS_search
# WavesFEF_helpers.py

from os import times
import numpy as np
from scipy import interpolate
import pandas as pd


import matplotlib.pyplot as plt
from matplotlib.pyplot import figure, close, text, imshow, ylim
from matplotlib import colors
from matplotlib import cm
from IPython.display import display

from scipy.signal import find_peaks
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from matplotlib.gridspec import GridSpec

from skimage import measure

from pickle import dump,load,HIGHEST_PROTOCOL
def save_pkl(output_path,obj,name):
    with open(output_path+ name + '.pkl', 'wb') as f:
       dump(obj, f, HIGHEST_PROTOCOL)

def load_pkl(output_path,name):
    with open(output_path + name + '.pkl', 'rb') as f:
        return load(f)


# magic print
def mp(*args):
    eval_string = 'print('
    for var_string in args:
        eval_string += repr(var_string)+"+'.shape =',"+var_string+'.shape,'+var_string+'.dtype,'
    eval_string += ')'
    return eval_string

def pr(var_string):
    return eval(mp(var_string))

# complex value singular value decomposition
def C_TW(phi_cts,nBases=3,bases_only=False,use_bases=None):
    # phi_cts is a 3D array of complex values (trials, sensors, frequencies)
    # nBases is the number of bases to be used
    # bases_only is a flag to return only the bases
    # use_bases is a flag to use a set of bases
    phi_Cs = phi_cts.reshape(-1,phi_cts.shape[-1])
    phi_cent = phi_Cs - phi_Cs.mean(0)
    if use_bases is None:
        COV = phi_cent.T.conj()@phi_cent
        u,s,vh = np.linalg.svd(COV)
        print('Percentage variance',100.0*s[:nBases]/s.sum())
        bases_sb = vh[:nBases].T
    else: bases_sb = use_bases
    if bases_only==False:
        betas_Cb = phi_cent.dot(bases_sb.conj())
        model_Cs = np.exp(1j*np.angle(bases_sb.dot(betas_Cb.T).T))
        model_cts = model_Cs.reshape(phi_cts.shape)
        fit_C = (phi_Cs/model_Cs).mean(-1).real
        fit_ct = fit_C.reshape(phi_cts.shape[0],phi_cts.shape[1])
        betas_ctb = betas_Cb.reshape(phi_cts.shape[0],-1,bases_sb.shape[1])
        return bases_sb,fit_ct,betas_ctb,model_cts 
    else: return bases_sb

# real value singular value decomposition
def R_TW(uphase_cts,nBases=3,bases_only=False,use_bases=None):
    uphase_Cs = uphase_cts.reshape(-1,uphase_cts.shape[-1])
    uphase_cent = uphase_Cs - uphase_Cs.mean(0)
    if use_bases is None:
        COV = uphase_cent.T@uphase_cent
        u,s,vt = np.linalg.svd(COV)
        print('Percentage variance',100.0*s[:nBases]/s.sum())
        #u,s,vt = np.linalg.svd(uphase_Cs,full_matrices=False)
        #print('Percentage root variance',100.0*s[:nBases]/s.sum())
        #eval(mp('u','vt'))
        bases_sb = vt[:nBases].T
    else:
        bases_sb = use_bases
        # get variance explained even with preset bases
        projs = uphase_cent @ bases_sb
        var_per_basis = np.sum(projs**2, axis=0)
        total_var = np.sum(uphase_cent**2)
        print("Percentage variance", 100.0 * var_per_basis / total_var)
    if bases_only==False:
        print('bases_sb',bases_sb.min(),bases_sb.max())
        betas_Cb = uphase_cent.dot(bases_sb)
        #betas_Cb = uphase_Cs.dot(np.linalg.pinv(bases_sb).T)
        print('betas_Cb',betas_Cb.min(),betas_Cb.max())
        model_Cs = betas_Cb.dot(bases_sb.T)
        print('model_Cs',model_Cs.min(),model_Cs.max())
        model_cts = model_Cs.reshape(uphase_cts.shape)
        covariance_um = (uphase_cent * (model_Cs-model_Cs.mean(0))).sum(1)
        norming_um = np.sqrt((uphase_cent**2).sum(1) * ((model_Cs-model_Cs.mean(0))**2).sum(1))
        rs = covariance_um / norming_um
        Rs = np.array(rs)**2
        fit_ct = Rs.reshape(uphase_cts.shape[0],uphase_cts.shape[1])
        print('fit_ct',fit_ct.min(),fit_ct.max())
        betas_ctb = betas_Cb.reshape(uphase_cts.shape[0],-1,bases_sb.shape[1])
        return bases_sb,fit_ct,betas_ctb,model_cts
    else: return bases_sb
    
def phase_plot(bases_sb,frequency_or_frequency_range,contact_xyz,vector_name='wave map',mag=False,figout=None): #assumes complex valued bases
    print('Plotting phases')
    nBases = bases_sb.shape[1]
    cols = 3
    rows = (nBases//3)+1
    fig = figure(figsize=(cols*8,rows*8),dpi=200)
    axs = []
    if mag: alpha = np.absolute(bases_sb)/np.absolute(bases_sb).max()
    else: alpha = np.ones(bases_sb.shape,float)
    for b in range(nBases):
        axs += [fig.add_subplot(rows,cols,b+1,projection='3d')]
        axs[b].view_init(elev=90,azim=-90)
        if type(frequency_or_frequency_range)==float: axs[b].set_title('Frequency %.1fHz %s %d'%(frequency_or_frequency_range,vector_name,b+1))
        else: axs[b].set_title('Frequencies %.1f to %.1fHz %s %d'%(frequency_or_frequency_range[0],frequency_or_frequency_range[1],vector_name,b+1))
        for s,xyz in enumerate(contact_xyz):
            color = cm.hsv(np.angle(bases_sb[s,b]) / (2.0*np.pi) + 0.5) #put angles on range 0 to 1
            axs[b].plot(xyz[0],xyz[1],xyz[2],'.',markersize=20.0,markerfacecolor=color,markeredgecolor=None,alpha=alpha[s,b])
            axs[b].plot(xyz[0],xyz[1],xyz[2],'.',markersize=20.0,markeredgecolor=color,fillstyle='none',alpha=1.0)
            axs[b].set_aspect('equal')
    fig.subplots_adjust(wspace=0.0, hspace=0.0)
    if figout is not None: 
        fig.savefig(figout+'.png',facecolor='white',transparent=False)
        fig.savefig(figout+'.svg',facecolor='white',transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig
    
def power_plot(bases_sb,frequency_or_frequency_range,contact_xyz,vector_name='power topography',figout=None):
    print('Plotting power')
    bases_min = bases_sb.min()
    bases_max = bases_sb.max()
    nBases = bases_sb.shape[1]
    cols = 3
    rows = (nBases//3)+1
    fig = figure(figsize=(cols*8,rows*8),dpi=200)
    axs = []
    for b in range(nBases):
        axs += [fig.add_subplot(rows,cols,b+1,projection='3d')]
        axs[b].view_init(elev=90,azim=-90)
        if type(frequency_or_frequency_range)==float: axs[b].set_title('Frequency %.1fHz %s %d'%(frequency_or_frequency_range,vector_name,b+1))
        else: axs[b].set_title('Frequencies %.1f to %.1fHz %s %d'%(frequency_or_frequency_range[0],frequency_or_frequency_range[1],vector_name,b+1))
        for s,xyz in enumerate(contact_xyz):
            unit_range = (bases_sb[s,b]-bases_min) / (bases_max-bases_min) #put log power on range 0 to 1
            color = cm.hot(unit_range)
            axs[b].plot(xyz[0],xyz[1],xyz[2],'.',markersize=20.0,markerfacecolor=color,markeredgecolor=None,alpha=unit_range)
            axs[b].plot(xyz[0],xyz[1],xyz[2],'.',markersize=20.0,markeredgecolor=color,fillstyle='none',alpha=1.0)
            axs[b].set_aspect('equal')
    fig.subplots_adjust(wspace=0.0, hspace=0.0)
    if figout is not None: 
        fig.savefig(figout+'.png',facecolor='white',transparent=False)
        fig.savefig(figout+'.svg',facecolor='white',transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig
    
def simple_check_data(data_fcts,stream,this_trial,upto_samples,upto_sensors):
    fig = figure(figsize=(4,2*stream.p.nFrequencies))
    axs = []
    for fr in range(stream.p.nFrequencies):
        data_cts = data_fcts[fr]
        axs += [fig.add_subplot(stream.p.nFrequencies,1,fr+1)]
        axs[fr].plot(data_cts[this_trial].real[:upto_samples,:upto_sensors])
    display(fig)
    fig.clf()
    close(fig)
    del fig

def timeXfrequency_subject(title,subj,stream,fit_fct,vmin,vmax,tmin):
    #title is a string that will appear as the plot title and the prefix for the saved file
    #subj is index to the subject name in sub_strings
    #stream is the parameter object
    #fit_fct is the real values to be plotted
    #vmin, vmax can be set to the data min and max or some other range
    #tmin is the beginning time-stamp of the t values in ms (e.g. -200)
    colormap = cm.jet
    #colormap.set_under('w')
    fig = figure(figsize=(30,5))
    ax = fig.add_subplot(1,1,1)
    meanfit = fit_fct.mean(1)
    p = ax.pcolormesh(meanfit,cmap=colormap,vmin=vmin,vmax=vmax) #cold to hot
    ax.set_xlabel('Time (ms)')
    
    # from David
    #xticks = ax.get_xticks()
    #offset_xticks = xticks-tmin/stream.p.tdel #in samples
    #ax.set_xticks(offset_xticks[:-1])
    #ax.set_xticklabels((tmin+stream.p.tdel*offset_xticks).astype(int)[:-1]) #in ms
    
    # fix time axis
    n_times = fit_fct.shape[-1]
    xtick_labels = np.arange(-2000, 6000, 1000)  # from -2000 up to +5000 (adjust as needed)
    sample_positions = (xtick_labels - tmin) / (stream.p.TSSamples / (n_times - 1))
    ax.set_xticks(sample_positions)
    ax.set_xticklabels(xtick_labels)

    ax.set_ylabel('Frequency (Hz)')
    ax.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax.set_yticklabels(stream.p.freqs[::4])
    fig.colorbar(p)
    title = title+' %s %.2f to %.2fHz nBases %d'%(stream.p.sub_strings[subj],stream.p.freqs[0],stream.p.freqs[-1],stream.p.nBases)
    ax.set_title = title
    fig_file = stream.p.imaging_path+title.replace(' ','')+'.png'
    fig.savefig(fig_file,facecolor='white',transparent=False)
    fig_file = stream.p.imaging_path+title.replace(' ','')+'.svg'
    fig.savefig(fig_file,facecolor='white',transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig

def r_R(X,Y): #real regression
    #print(X.shape,Y.shape,end=' ')
    B = np.linalg.inv(X.T@X)@(X.T@Y)
    #print(B.shape)
    return B

def detrend_spectrum(freqs,spectrum):
    x = np.arange(freqs.shape[0])[:,np.newaxis]
    x0 = np.ones(freqs.shape[0])[:,np.newaxis]
    X = np.concatenate((x,x0),axis=1)
    Y = spectrum[:,np.newaxis]
    beta = r_R(X,Y)
    model = X@beta
    spectrum -= model.reshape(-1)
    return spectrum    

def interpolate_xyz_using_sphere(CxCyCz,max_of_mins,radius,theta_resolution,phi_resolution,mask=None):
    sphere = pv.Sphere(radius=radius,theta_resolution=theta_resolution,phi_resolution=phi_resolution)
    XYZ = sphere.points
    #normalize initial coodinates, after applying optional mask
    if type(mask)==np.ndarray: Nx,Nz,Ny = np.array(CxCyCz[mask,:]/np.linalg.norm(CxCyCz[mask,:],axis=1)[:,np.newaxis]).T #unit sphere dim,node
    else: Nx,Nz,Ny = np.array(CxCyCz/np.linalg.norm(CxCyCz,axis=1)[:,np.newaxis]).T #unit sphere dim,node
    xyz = np.concatenate((Nx[:,np.newaxis],Ny[:,np.newaxis],Nz[:,np.newaxis]),axis=1)
    differences = xyz[:,np.newaxis,:] - XYZ[np.newaxis,:,:]
    distances = np.sqrt((differences**2).sum(-1))
    umins = distances.min(0) #mins for each node on unit sphere
    print(umins.shape)
    SX,SY,SZ = sphere.points.T
    SX[umins>max_of_mins] = np.nan
    SY[umins>max_of_mins] = np.nan
    SZ[umins>max_of_mins] = np.nan
    interpolator_x = interpolate.Rbf(Nx,Ny,Nz,Nx)
    interpolator_y = interpolate.Rbf(Nx,Ny,Nz,Ny)
    interpolator_z = interpolate.Rbf(Nx,Ny,Nz,Nz)
    IX = interpolator_x(SX,SY,SZ)
    IY = interpolator_y(SX,SY,SZ)
    IZ = interpolator_z(SX,SY,SZ)
    return SX,SY,SZ,IX,IY,IZ #normalized object coordinates, spherical coordinates, iterpolated object coordinates

def plot_interpolated_object_and_phases_from_complex_basis(fig_file,phi_cts,cxcycz,CxCyCz,cmap,max_of_mins,axtitles,
        dpi=600,opacity=0.5,radius=1.0,theta_resolution=1440,phi_resolution=720,mask=None):
    
    from mpl_toolkits.mplot3d import Axes3D  # required for 3D scatter / plot
    import pyvista as pv
    from mayavi import mlab
    # fix_mayavi_indexing, side_front_plan, png_to_mov missing for the 3D plots
    
    if type(mask)==np.ndarray: nx,nz,ny = np.array(cxcycz[mask,:]/np.linalg.norm(cxcycz[mask,:],axis=1)[:,np.newaxis]).T #unit sphere dim,node
    else: nx,nz,ny = np.array(cxcycz/np.linalg.norm(cxcycz,axis=1)[:,np.newaxis]).T #unit sphere dim,node
    SX,SY,SZ,IX,IY,IZ = interpolate_xyz_using_sphere(CxCyCz,max_of_mins,radius,theta_resolution,phi_resolution)
    phi_Cs = phi_cts.reshape(-1,phi_cts.shape[-1])
    phi_CS = np.zeros((phi_Cs.shape[0],SX.shape[0]),complex)
    fig = figure(figsize=(15,5*phi_Cs.shape[0]),dpi=dpi)
    for C in range(phi_Cs.shape[0]):
        interpolator_s = interpolate.Rbf(nx,ny,nz,phi_Cs[C]) #complex-valued phases to be interpolated between the cartesian sensor coordinates
        S = interpolator_s(SX,SY,SZ) #interpolate phase values onto the spherical coordinates
        phi_CS[C,:] = S #save for ron
        mesh = pv.Sphere(radius=radius,theta_resolution=theta_resolution,phi_resolution=phi_resolution)
        mesh.points = np.concatenate((IX[:,np.newaxis],IY[:,np.newaxis],IZ[:,np.newaxis]),axis=1)
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(mesh, scalars=np.angle(S),colormap=cmap,opacity=opacity,smooth_shading=True,interpolate_before_map=True,
                style='surface', line_width=1, rgba=False)
        plotter.camera_position = 'xz'
        plotter.set_viewup([0, 1, 0])
        plotter.remove_scalar_bar()
        plotter.camera.zoom(1.65)
        arr = plotter.screenshot(None, window_size=[2000,1500])
        ax1 = fig.add_subplot(phi_Cs.shape[0],3,C*3+1)
        ax1.axis('off')
        ax1.imshow(arr,interpolation=None)
        ax1.set_title(axtitles[C])
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(mesh, scalars=np.angle(S),colormap=cmap,opacity=opacity,smooth_shading=True,interpolate_before_map=True,
                style='surface', line_width=1, rgba=False)
        plotter.camera_position = 'xy'
        plotter.set_viewup([0, 1, 0])
        plotter.remove_scalar_bar()
        plotter.camera.zoom(1.65)
        arr = plotter.screenshot(None, window_size=[2000,1500])
        ax2 = fig.add_subplot(phi_Cs.shape[0],3,C*3+2)
        ax2.axis('off')
        ax2.imshow(arr,interpolation=None)
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(mesh, scalars=np.angle(S),colormap=cmap,opacity=opacity,smooth_shading=True,interpolate_before_map=True,
                style='surface', line_width=1, rgba=False)
        plotter.camera_position = 'yz'
        plotter.set_viewup([0, 0, 1])
        plotter.remove_scalar_bar()
        plotter.camera.zoom(1.65)
        arr = plotter.screenshot(None, window_size=[2000,1500])
        ax3 = fig.add_subplot(phi_Cs.shape[0],3,C*3+3)
        ax3.axis('off')
        ax3.imshow(arr,interpolation=None)
    fig.savefig(fig_file,facecolor='white',transparent=False)
    display(fig)
    fig.clf()
    close(fig)
    del fig
    return phi_CS

def plot_surfaces_with_sensor_phase(subject,axtitles,mesh_v,mesh_t,sensor_coords,phi_cts,
        scale_factor=1.0,pngout=None,gifpath=None,fps=10,figout=None,annotation_coords='None',annotation_labels='None'):
    mesh_v = fix_mayavi_indexing(mesh_v)
    sensor_coords = fix_mayavi_indexing(sensor_coords)
    plan_mesh = side_front_plan(mesh_v,'plan')
    plan_coor = side_front_plan(sensor_coords,'plan')
    front_mesh = side_front_plan(mesh_v,'front')
    front_coor = side_front_plan(sensor_coords,'front')
    if annotation_coords!='None':
        annotation_coords = fix_mayavi_indexing(annotation_coords)
        plan_annotation_coords = side_front_plan(annotation_coords,'plan')
        front_annotation_coords = side_front_plan(annotation_coords,'front')
    phi_Cs = phi_cts.reshape(-1,phi_cts.shape[-1])
    #eval(mp('phi_Cs'))
    #print('Subject',subject)
    if pngout==None:
        fig = figure(figsize=(15,5*phi_Cs.shape[0]),dpi=600)
        for C in range(phi_Cs.shape[0]):
            mlab.figure(1,bgcolor=(1,1,1),fgcolor=(0,0,0),size=(4000,4000))
            mlab.view(0,0)
            mesh = mlab.triangular_mesh(scale_factor*mesh_v[:,0],scale_factor*mesh_v[:,1],scale_factor*mesh_v[:,2],mesh_t,color=(1,1,1),opacity=0.1)
            #eval(mp('sensor_coords[:,0]'))
            #eval(mp('(np.angle(phi_Cs[C])/(2.0*np.pi)+0.5)'))
            # if verbose:
            #     print('C, np.angle(phi_Cs[C])/(2.0*np.pi)+0.5')
            #     print(C, np.angle(phi_Cs[C])/(2.0*np.pi)+0.5)
            sensors = mlab.points3d(sensor_coords[:,0],sensor_coords[:,1],sensor_coords[:,2],np.angle(phi_Cs[C])/(2.0*np.pi)+0.5,vmin=0,vmax=1,mode="sphere",scale_factor=5.0,resolution=32,colormap='hsv')
            sensors.glyph.scale_mode = 'scale_by_vector'
            if annotation_labels!='None':
                AL = annotation_labels[C]
                for i,coor in enumerate(annotation_coords):
                    print(coor,AL[i])
                    mlab.text3d(coor[0],coor[1],coor[2],'       '+AL[i],scale=(2.5,2.5,2.5),orientation=(0,0,0))
            arr1 = mlab.screenshot()
            ax1 = fig.add_subplot(phi_Cs.shape[0],3,C*3+1)
            ax1.axis('off')
            ax1.imshow(arr1,interpolation=None)
            ax1.set_title(axtitles[C])
            mlab.close(1)
            mlab.figure(1,bgcolor=(1,1,1),fgcolor=(0,0,0),size=(4000,4000))
            mlab.view(0,0)
            mesh = mlab.triangular_mesh(scale_factor*plan_mesh[:,0],scale_factor*plan_mesh[:,1],scale_factor*plan_mesh[:,2],mesh_t,color=(1,1,1),opacity=0.1)
            #eval(mp('plan_coor[:,0]'))
            sensors = mlab.points3d(plan_coor[:,0],plan_coor[:,1],plan_coor[:,2],np.angle(phi_Cs[C])/(2.0*np.pi)+0.5,vmin=0,vmax=1,mode="sphere",scale_factor=5.0,resolution=32,colormap='hsv')
            sensors.glyph.scale_mode = 'scale_by_vector'
            if annotation_labels!='None':
                AL = annotation_labels[C]
                for i,coor in enumerate(plan_annotation_coords): mlab.text3d(coor[0],coor[1],coor[2],'       '+AL[i],scale=(2.5,2.5,2.5),orientation=(0,0,0))
            arr2 = mlab.screenshot()
            ax2 = fig.add_subplot(phi_Cs.shape[0],3,C*3+2)
            ax2.axis('off')
            ax2.imshow(arr2,interpolation=None)
            mlab.close(1)
            mlab.figure(1,bgcolor=(1,1,1),fgcolor=(0,0,0),size=(4000,4000))
            mlab.view(0,0)
            mesh = mlab.triangular_mesh(scale_factor*front_mesh[:,0],scale_factor*front_mesh[:,1],scale_factor*front_mesh[:,2],mesh_t,color=(1,1,1),opacity=0.1)
            #eval(mp('front_coor[:,0]'))
            sensors = mlab.points3d(front_coor[:,0],front_coor[:,1],front_coor[:,2],np.angle(phi_Cs[C])/(2.0*np.pi)+0.5,vmin=0,vmax=1,mode="sphere",scale_factor=5.0,resolution=32,colormap='hsv')
            sensors.glyph.scale_mode = 'scale_by_vector'
            if annotation_labels!='None':
                AL = annotation_labels[C]
                for i,coor in enumerate(front_annotation_coords): mlab.text3d(coor[0],coor[1],coor[2],'       '+AL[i],scale=(2.5,2.5,2.5),orientation=(0,0,0))
            arr3 = mlab.screenshot()
            ax3 = fig.add_subplot(phi_Cs.shape[0],3,C*3+3)
            ax3.axis('off')
            ax3.imshow(arr3,interpolation=None)
            mlab.close(1)
        subject_annotation = 'Subject '+ subject
        text(-3500,4000,subject_annotation,fontsize=10,color="black")
        if figout is not None: fig.savefig(figout,facecolor='white',transparent=False)
        else:
            rect = fig.patch
            rect.set_facecolor('white')
            display(fig)
        fig.clf()
        close(fig)
        del fig
    else:
        for C in range(phi_Cs.shape[0]):
            i = 0
            for theta in np.linspace(0,2.0*np.pi,num=120,endpoint=False):
                print('%.3f'%theta,end=' ')
                fig = figure(figsize=(15,5),dpi=300)
                mlab.figure(1,bgcolor=(1,1,1),fgcolor=(0,0,0),size=(2000,2000))
                mlab.view(0,0)
                mesh = mlab.triangular_mesh(scale_factor*mesh_v[:,0],scale_factor*mesh_v[:,1],mesh_v[:,2],mesh_t,color=(1,1,1),opacity=0.1)
                #eval(mp('sensor_coords[:,0]'))
                #eval(mp('(np.angle(phi_Cs[C])/(2.0*np.pi)+0.5)'))
                sensors = mlab.points3d(sensor_coords[:,0],sensor_coords[:,1],sensor_coords[:,2],np.angle(phi_Cs[C]*np.exp(1j*theta))/(2.0*np.pi)+0.5,vmin=0,vmax=1,mode="sphere",scale_factor=5.0,resolution=32,colormap='hsv')
                sensors.glyph.scale_mode = 'scale_by_vector'
                arr1 = mlab.screenshot()
                ax1 = fig.add_subplot(1,3,1)
                ax1.axis('off')
                ax1.imshow(arr1,interpolation=None)
                ax1.set_title(axtitles[C])
                mlab.close(1)
                mlab.figure(1,bgcolor=(1,1,1),fgcolor=(0,0,0),size=(2000,2000))
                mlab.view(0,0)
                mesh = mlab.triangular_mesh(scale_factor*plan_mesh[:,0],scale_factor*plan_mesh[:,1],scale_factor*plan_mesh[:,2],mesh_t,color=(1,1,1),opacity=0.1)
                #eval(mp('plan_coor[:,0]'))
                sensors = mlab.points3d(plan_coor[:,0],plan_coor[:,1],plan_coor[:,2],np.angle(phi_Cs[C]*np.exp(1j*theta))/(2.0*np.pi)+0.5,vmin=0,vmax=1,mode="sphere",scale_factor=5.0,resolution=32,colormap='hsv')
                sensors.glyph.scale_mode = 'scale_by_vector'
                arr2 = mlab.screenshot()
                ax2 = fig.add_subplot(1,3,2)
                ax2.axis('off')
                ax2.imshow(arr2,interpolation=None)
                mlab.close(1)
                mlab.figure(1,bgcolor=(1,1,1),fgcolor=(0,0,0),size=(2000,2000))
                mlab.view(0,0)
                mesh = mlab.triangular_mesh(scale_factor*front_mesh[:,0],scale_factor*front_mesh[:,1],scale_factor*front_mesh[:,2],mesh_t,color=(1,1,1),opacity=0.1)
                #eval(mp('front_coor[:,0]'))
                sensors = mlab.points3d(front_coor[:,0],front_coor[:,1],front_coor[:,2],np.angle(phi_Cs[C]*np.exp(1j*theta))/(2.0*np.pi)+0.5,vmin=0,vmax=1,mode="sphere",scale_factor=5.0,resolution=32,colormap='hsv')
                sensors.glyph.scale_mode = 'scale_by_vector'
                arr3 = mlab.screenshot()
                ax3 = fig.add_subplot(1,3,3)
                ax3.axis('off')
                ax3.imshow(arr3,interpolation=None)
                mlab.close(1)
                subject_annotation = 'Subject '+ subject.replace('subject','')
                text(-4000,2000,subject_annotation,fontsize=10,color="black")
                fig_file = pngout+'image%05d.png'%(i)
                fig.savefig(fig_file,facecolor='white',transparent=False)
                fig.clf()
                close(fig)
                del fig
                i += 1
            print()
            png_to_mov('%s_%s.mp4'%(subject,axtitles[C].replace(' ','_').replace('\n','_')),pngout,gifpath,fps=fps)

# plot time X frequency colormap for a single subject
def timeXfrequency_suj(title, stream, lpow_fct, tmin, tlim=None, vlim=None, baseline=None):
    # title is a string that will appear as the plot title and the prefix for the saved file
    # subj is index to the subject name in sub_strings
    # stream is the parameter object
    # lpow_fct is the real values to be plotted
    # tmin is the time of the first sample in ms (e.g. -1500)
    # tlim is the time limits for the x axis in ms (e.g. (-200, 600))
    # vlim is the color limits for the plot (e.g. (0, 5))
    # baseline is a tuple of time limits in ms for the baseline period (e.g. (-500, -200))
    
    # baseline correction to de-ramping
    if baseline is not None:
        baseline_start = baseline[0]
        baseline_end = baseline[1]
        baseline_idx = np.where((np.arange(lpow_fct.shape[2])*stream.p.tdel + tmin >= baseline_start) & (np.arange(lpow_fct.shape[2])*stream.p.tdel + tmin <= baseline_end))[0]
        baseline = lpow_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
        spectrum = lpow_fct - baseline
    else:
        spectrum = lpow_fct.copy()
    
    # trial averaging
    mean_fct = spectrum.mean(axis=1) # shape (nFrequencies, nTimes)
    
    # plotting
    colormap = cm.jet
    colormap.set_under('w')
    fig = figure(figsize=(30,5))
    ax = fig.add_subplot(1,1,1)
   
    # set time vector edges for pcolormesh
    n_times = mean_fct.shape[-1]
    t_edges = tmin + np.arange(n_times+1) * stream.p.tdel  # length = n_times + 1

    # set vmin and vmax for color limits
    if vlim is None:
        vmin = mean_fct.min()
        vmax = mean_fct.max()
    else:
        vmin = vlim[0]
        vmax = vlim[1]
    # plot the time-frequency colormap
    p = ax.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_fct, 
                    cmap=colormap, vmin=vmin, vmax=vmax) 
    
    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 500)
    ax.set_xticks(xtick_labels)
    ax.set_xticklabels(xtick_labels)    
    ax.set_xlabel('Time (ms)')
    # y axis settings
    ax.set_ylabel('Frequency (Hz)')
    ax.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax.set_yticklabels(stream.p.freqs[::4])
    fig.colorbar(p)
    if tlim is not None:
        ax.set_xlim(tlim[0], tlim[1])
    # title and saving
    title = title+' %.2f to %.2fHz nBases %d'%(stream.p.freqs[0],stream.p.freqs[-1],stream.p.nBases)
    ax.set_title(title)
    fig_file = stream.p.imaging_path+title.replace(' ','')+'.png'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    fig_file = stream.p.imaging_path+title.replace(' ','')+'.svg'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig

# plot time X frequency colormap for a single subject, two conditions
def timeXfrequency_suj_conds(title, stream, lpow_cond1_fct, lpow_cond2_fct, cond1='cond1', cond2='cond2', tmin=-1500, tlim=None, vlim=None, baseline=None, COI=False, TMS_latency=None, cmap=None, sig_mask_ft_cond1=None, sig_mask_ft_cond2=None):
    # same as timeXfrequency_lpow but for two conditions, easy to compare
    
    # baseline correction to de-ramping: only for logged power
    if baseline is not None:
        baseline_start = baseline[0]
        baseline_end = baseline[1]
        baseline_idx = np.where((np.arange(lpow_cond1_fct.shape[2])*stream.p.tdel + tmin >= baseline_start) & (np.arange(lpow_cond1_fct.shape[2])*stream.p.tdel + tmin <= baseline_end))[0]
        baseline_cond1 = np.nanmean(lpow_cond1_fct[:, :, baseline_idx], axis=2, keepdims=True)
        baseline_cond2 = np.nanmean(lpow_cond2_fct[:, :, baseline_idx], axis=2, keepdims=True)
        spectrum_cond1 = lpow_cond1_fct - baseline_cond1
        spectrum_cond2 = lpow_cond2_fct - baseline_cond2
    else:
        spectrum_cond1 = lpow_cond1_fct.copy()
        spectrum_cond2 = lpow_cond2_fct.copy()

    # trial averaging
    mean_cond1_fct = np.nanmean(spectrum_cond1, axis=1) # shape (nFrequencies, nTimes)
    mean_cond2_fct = np.nanmean(spectrum_cond2, axis=1) # shape (nFrequencies, nTimes)
    
    # Define cone of influence parameters
    if COI: 
        freqs = np.array(stream.p.freqs)
        N_cycles = stream.p.N_cycles
        t_half = N_cycles / (2.0 * freqs) * 1000 # compute half-width (ms) for each frequency

    # plotting
    if cmap is None:
        colormap = cm.jet
    else:
        colormap = cmap
    colormap.set_under('w')
    fig = figure(figsize=(20,10))
    ax_1 = fig.add_subplot(2,1,1)
    ax_1.set_title(cond1)
    # set time vector edges for pcolormesh
    n_times = mean_cond1_fct.shape[-1]
    t_edges = tmin + np.arange(n_times+1) * stream.p.tdel  # length = n_times + 1

    # set vmin and vmax for color limits
    if vlim is None:
        vmin = np.min([mean_cond1_fct.min(), mean_cond2_fct.min()])
        vmax = np.max([mean_cond1_fct.max(), mean_cond2_fct.max()])
    else:
        vmin = vlim[0]
        vmax = vlim[1]
    # plot the time-frequency colormap
    p_1 = ax_1.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_cond1_fct, 
                    cmap=colormap, vmin=vmin, vmax=vmax)
    ax_1.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    # ==== SIGNIFICANCE MASK OVERLAY ====
    if sig_mask_ft_cond1 is not None:
        ax_1.contour(
            t_edges[:-1],
            np.arange(stream.p.nFrequencies),
            sig_mask_ft_cond1.astype(int),
            levels=[0.5],
            colors='white',
            linewidths=2.0,
            zorder=12
        )
        
    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 200)
    ax_1.set_xticks(xtick_labels)
    ax_1.set_xticklabels(xtick_labels)    
    ax_1.set_xlabel('Time (ms)')
    # y axis settings
    ax_1.set_ylabel('Frequency (Hz)')
    ax_1.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax_1.set_yticklabels(stream.p.freqs[::4])
    fig.colorbar(p_1)
    # add cone of influence if needed
    if COI:
        for latency in TMS_latency:
            y_idx = np.arange(len(freqs)) + 0.5
            # subtle semi-transparent shading
            ax_1.fill_betweenx(
                y_idx, latency - t_half, latency + t_half,
                color='k', alpha=0.08, linewidth=0, zorder=5
            )
            # thinner, smoother dashed edges
            ax_1.plot(latency - t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            ax_1.plot(latency + t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            # clean central line
            ax_1.axvline(latency, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    if tlim is not None:
        ax_1.set_xlim(tlim[0], tlim[1])

    ax_2 = fig.add_subplot(2,1,2)
    p_2 = ax_2.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_cond2_fct, 
                cmap=colormap, vmin=vmin, vmax=vmax)
    ax_2.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    # ==== SIGNIFICANCE CONTOUR ====
    if sig_mask_ft_cond2 is not None:
        ax_2.contour(
            t_edges[:-1],
            np.arange(stream.p.nFrequencies),
            sig_mask_ft_cond2.astype(int),
            levels=[0.5],
            colors='white',
            linewidths=2.0,
            zorder=12
        )

    ax_2.set_title(cond2)
    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 200)
    ax_2.set_xticks(xtick_labels)
    ax_2.set_xticklabels(xtick_labels)    
    ax_2.set_xlabel('Time (ms)')
    # y axis settings
    ax_2.set_ylabel('Frequency (Hz)')
    ax_2.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax_2.set_yticklabels(stream.p.freqs[::4])
    fig.colorbar(p_2)
    # add cone of influence if needed
    if COI:
        for latency in TMS_latency:
            y_idx = np.arange(len(freqs)) + 0.5
            # subtle semi-transparent shading
            ax_2.fill_betweenx(
                y_idx, latency - t_half, latency + t_half,
                color='k', alpha=0.08, linewidth=0, zorder=5
            )
            # thinner, smoother dashed edges
            ax_2.plot(latency - t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            ax_2.plot(latency + t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            # clean central line
            ax_2.axvline(latency, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    if tlim is not None:
        ax_2.set_xlim(tlim[0], tlim[1])

    # title and saving
    title = title+' %.2f to %.2fHz nBases %d'%(stream.p.freqs[0],stream.p.freqs[-1],stream.p.nBases)
    fig.suptitle(title)
    fig_file = 'Figures/'+title.replace(' ','')+'.png'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    fig_file = 'Figures/'+title.replace(' ','')+'.svg'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig

# plot time X frequency colormap for a single subject, two conditions
def timeXfrequency_suj_conds_png(title, stream, lpow_cond1_fct, lpow_cond2_fct, cond1='cond1', cond2='cond2', tmin=-1500, tlim=None, vlim=None, baseline=None, COI=False, TMS_latency=None, cmap=None, sig_mask_ft_cond1=None, sig_mask_ft_cond2=None):
    # same as timeXfrequency_lpow but for two conditions, easy to compare
    
    # baseline correction to de-ramping: only for logged power
    if baseline is not None:
        baseline_start = baseline[0]
        baseline_end = baseline[1]
        baseline_idx = np.where((np.arange(lpow_cond1_fct.shape[2])*stream.p.tdel + tmin >= baseline_start) & (np.arange(lpow_cond1_fct.shape[2])*stream.p.tdel + tmin <= baseline_end))[0]
        baseline_cond1 = np.nanmean(lpow_cond1_fct[:, :, baseline_idx], axis=2, keepdims=True)
        baseline_cond2 = np.nanmean(lpow_cond2_fct[:, :, baseline_idx], axis=2, keepdims=True)
        spectrum_cond1 = lpow_cond1_fct - baseline_cond1
        spectrum_cond2 = lpow_cond2_fct - baseline_cond2
    else:
        spectrum_cond1 = lpow_cond1_fct.copy()
        spectrum_cond2 = lpow_cond2_fct.copy()

    # trial averaging
    mean_cond1_fct = np.nanmean(spectrum_cond1, axis=1) # shape (nFrequencies, nTimes)
    mean_cond2_fct = np.nanmean(spectrum_cond2, axis=1) # shape (nFrequencies, nTimes)

    # plotting
    if cmap is None:
        colormap = cm.jet
    else:
        colormap = cmap
    colormap.set_under('w')
    fig = figure(figsize=(20,10))
    ax_1 = fig.add_subplot(2,1,1)
    
    # set time vector edges for pcolormesh
    n_times = mean_cond1_fct.shape[-1]
    t_edges = tmin + np.arange(n_times+1) * stream.p.tdel  # length = n_times + 1

    # set vmin and vmax for color limits
    if vlim is None:
        vabs = np.max([
            np.abs(mean_cond1_fct).max(),
            np.abs(mean_cond2_fct).max()
        ])
        vmin = -vabs
        vmax = vabs
    else:
        vmin = vlim[0]
        vmax = vlim[1]
    # plot the time-frequency colormap
    p_1 = ax_1.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_cond1_fct, 
                    cmap=colormap, vmin=vmin, vmax=vmax)

    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 200)
    ax_1.set_xticks(xtick_labels)
    ax_1.set_xticklabels(xtick_labels)    
    ax_1.set_xlabel('Time (ms)')
    # y axis settings
    ax_1.set_ylabel('Frequency (Hz)')
    ax_1.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax_1.set_yticklabels(stream.p.freqs[::4])
    ax_1.axis("off")
    fig.colorbar(p_1)
    
    if tlim is not None:
        ax_1.set_xlim(tlim[0], tlim[1])

    ax_2 = fig.add_subplot(2,1,2)
    p_2 = ax_2.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_cond2_fct, 
                cmap=colormap, vmin=vmin, vmax=vmax)
    
    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 200)
    ax_2.set_xticks(xtick_labels)
    ax_2.set_xticklabels(xtick_labels)    
    ax_2.set_xlabel('Time (ms)')
    # y axis settings
    ax_2.set_ylabel('Frequency (Hz)')
    ax_2.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax_2.set_yticklabels(stream.p.freqs[::4])
    ax_2.axis("off")
    fig.colorbar(p_2)
    if tlim is not None:
        ax_2.set_xlim(tlim[0], tlim[1])

    # title and saving
    title = title+' %.2f to %.2fHz nBases %d'%(stream.p.freqs[0],stream.p.freqs[-1],stream.p.nBases)
    fig.suptitle(title)
    fig_file = 'Figures/'+title.replace(' ','')+'.png'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    fig_file = 'Figures/'+title.replace(' ','')+'.svg'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig

def timeXfrequency_suj_conds_combined(title, stream, lpow_cond1_fct, lpow_cond2_fct, cond1='cond1', cond2='cond2', tmin=-1500, tlim=None, vlim=None, baseline=None, COI=False, TMS_latency=None, sig_mask_ft=None):
    # same as timeXfrequency_lpow but for two conditions, easy to compare
    # add axes for line plots on the left and bottom
    
    # baseline correction to de-ramping: only for logged power
    if baseline is not None:
        baseline_start = baseline[0]
        baseline_end = baseline[1]
        baseline_idx = np.where((np.arange(lpow_cond1_fct.shape[2])*stream.p.tdel + tmin >= baseline_start) & (np.arange(lpow_cond1_fct.shape[2])*stream.p.tdel + tmin <= baseline_end))[0]
        baseline_cond1 = lpow_cond1_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
        baseline_cond2 = lpow_cond2_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
        spectrum_cond1 = lpow_cond1_fct - baseline_cond1
        spectrum_cond2 = lpow_cond2_fct - baseline_cond2
    else:
        spectrum_cond1 = lpow_cond1_fct.copy()
        spectrum_cond2 = lpow_cond2_fct.copy()

    # trial averaging
    mean_cond1_fct = spectrum_cond1.mean(axis=1) # shape (nFrequencies, nTimes)
    mean_cond2_fct = spectrum_cond2.mean(axis=1) # shape (nFrequencies, nTimes)
    
    # set time vector edges for pcolormesh
    n_times = mean_cond1_fct.shape[-1]
    t_edges = tmin + np.arange(n_times+1) * stream.p.tdel  # length = n_times + 1
    
    # find peaks for line plots in tlim
    if tlim is not None:
        tlim_idx = np.where(t_edges >= tlim[0])[0][0], np.where(t_edges <= tlim[1])[0][-1]
    elif tlim is None:
        tlim_idx = 0, n_times
    cond1_power = mean_cond1_fct[:,tlim_idx[0]:tlim_idx[1]] # narrow down time range
    cond1_power_sum = np.sum(cond1_power, axis=0)  # sum across frequencies
    # find all local maxima
    peaks, _ = find_peaks(cond1_power_sum)
    # get the two largest peaks
    peak_values = cond1_power_sum[peaks]
    cond1_top2_idx = peaks[np.argsort(peak_values)[-2:]]  # indices of two largest peaks
    cond1_peak2_power = cond1_power[:, cond1_top2_idx[1]]
    cond1_peak1_power = cond1_power[:, cond1_top2_idx[0]]
    print("cond1 peaks at time indices:", cond1_top2_idx+tlim_idx[0])
    print("cond1 peak times (ms):", t_edges[cond1_top2_idx+tlim_idx[0]])

    cond2_power = mean_cond2_fct[:,tlim_idx[0]:tlim_idx[1]] # narrow down time range
    cond2_power_sum = np.sum(cond2_power, axis=0)  # sum across frequencies
    # find all local maxima
    peaks, _ = find_peaks(cond2_power_sum)
    # get the two largest peaks
    peak_values = cond2_power_sum[peaks]
    cond2_top2_idx = peaks[np.argsort(peak_values)[-2:]]  # indices of two largest peaks
    cond2_peak2_power = cond2_power[:, cond2_top2_idx[1]]
    cond2_peak1_power = cond2_power[:, cond2_top2_idx[0]]
    print("cond2 peaks at time indices:", cond2_top2_idx+tlim_idx[0])
    print("cond2 peak times (ms):", t_edges[cond2_top2_idx+tlim_idx[0]])
        
    # Define cone of influence parameters
    if COI: 
        freqs = np.array(stream.p.freqs)
        N_cycles = stream.p.N_cycles
        t_half = N_cycles / (2.0 * freqs) * 1000 # compute half-width (ms) for each frequency

    # plotting
    colormap = cm.jet
    colormap.set_under('w')
    fig = figure(figsize=(20,10))
    ax_1 = fig.add_subplot(2,1,1)
    ax_1.set_title(cond1)

    # set vmin and vmax for color limits
    if vlim is None:
        vmin = np.min([mean_cond1_fct.min(), mean_cond2_fct.min()])
        vmax = np.max([mean_cond1_fct.max(), mean_cond2_fct.max()])
    else:
        vmin = vlim[0]
        vmax = vlim[1]
    # plot the time-frequency colormap
    p_1 = ax_1.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_cond1_fct, 
                    cmap=colormap, vmin=vmin, vmax=vmax)
    ax_1.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    # ==== SIGNIFICANCE MASK OVERLAY ====
    if sig_mask_ft is not None:
        ax_1.contour(
            t_edges[:-1],
            np.arange(stream.p.nFrequencies),
            sig_mask_ft.astype(int),
            levels=[0.5],
            colors='red',
            linewidths=2.0,
            zorder=12
        )
          
    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 500)
    ax_1.set_xticks(xtick_labels)
    ax_1.set_xticklabels(xtick_labels)    
    ax_1.set_xlabel('Time (ms)')
    # y axis settings
    ax_1.set_ylabel('Frequency (Hz)')
    ax_1.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax_1.set_yticklabels(stream.p.freqs[::4])
    fig.colorbar(p_1)
    # add cone of influence if needed
    if COI:
        for latency in TMS_latency:
            y_idx = np.arange(len(freqs)) + 0.5
            # subtle semi-transparent shading
            ax_1.fill_betweenx(
                y_idx, latency - t_half, latency + t_half,
                color='k', alpha=0.08, linewidth=0, zorder=5
            )
            # thinner, smoother dashed edges
            ax_1.plot(latency - t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            ax_1.plot(latency + t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            # clean central line
            ax_1.axvline(latency, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    if tlim is not None:
        ax_1.set_xlim(tlim[0], tlim[1])
    
    # Create an inset on the left
    ax_inset = inset_axes(ax_1, width="10%", height="100%", loc='center left', 
                        bbox_to_anchor=(-0.15, 0, 1, 1),
                        bbox_transform=ax_1.transAxes, borderpad=0)
    ax_inset.plot(cond1_peak2_power, y_idx, color='red')  # plot power vs frequency
    peak_freq_idx = np.argmax(cond1_peak2_power[:9])
    ax_inset.axhline(y=peak_freq_idx + 0.5, color='red', linestyle='--')
    print("cond1 peak 2 frequency index:", peak_freq_idx)
    print("cond1 peak 2 frequency (Hz):", stream.p.freqs[peak_freq_idx])
    
    ax_inset.plot(cond1_peak1_power, y_idx, color='blue')  # plot power vs frequency
    peak_freq_idx = np.argmax(cond1_peak1_power[:9])
    ax_inset.axhline(y=peak_freq_idx + 0.5, color='blue', linestyle='--')
    print("cond1 peak 1 frequency index:", peak_freq_idx)
    print("cond1 peak 1 frequency (Hz):", stream.p.freqs[peak_freq_idx])
    
    # Match y-axis ticks and labels to main plot
    yticks = np.arange(stream.p.nFrequencies)[::4] + 0.5
    yticklabels = stream.p.freqs[::4]
    ax_inset.set_yticks(yticks)
    ax_inset.set_yticklabels(yticklabels)
    ax_inset.set_ylim(ax_1.get_ylim())
    ax_inset.set_xlabel('Power')
    ax_inset.set_xlim(-0.1,0.3)
    ax_inset.set_ylabel('')  # already labeled in main plot
    ax_inset.yaxis.set_tick_params(labelleft=False, labelright=True)
    ax_inset.yaxis.set_label_position("right")
    ax_inset.yaxis.tick_right()
    ax_inset.invert_xaxis()  # optional, looks nicer
    # Hide the top and right and left spines
    ax_inset.spines['top'].set_visible(False)
    ax_inset.spines['right'].set_visible(False)
    ax_inset.spines['left'].set_visible(False)
    # Keep only the bottom spine (x-axis)
    ax_inset.spines['bottom'].set_visible(True)
    ax_inset.yaxis.set_ticks([])  # remove y ticks for cleaner look
    
    ax_2 = fig.add_subplot(2,1,2)
    p_2 = ax_2.pcolormesh(t_edges, np.arange(stream.p.nFrequencies+1), mean_cond2_fct, 
                cmap=colormap, vmin=vmin, vmax=vmax)
    ax_2.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    # ==== SIGNIFICANCE MASK OVERLAY ====
    if sig_mask_ft is not None:
        ax_2.contour(
            t_edges[:-1],
            np.arange(stream.p.nFrequencies),
            sig_mask_ft.astype(int),
            levels=[0.5],
            colors='red',
            linewidths=2.0,
            zorder=12
        )
    ax_2.set_title(cond2)
    # x axis settings
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 500)
    ax_2.set_xticks(xtick_labels)
    ax_2.set_xticklabels(xtick_labels)    
    ax_2.set_xlabel('Time (ms)')
    # y axis settings
    ax_2.set_ylabel('Frequency (Hz)')
    ax_2.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax_2.set_yticklabels(stream.p.freqs[::4])
    fig.colorbar(p_2)
    # add cone of influence if needed
    if COI:
        for latency in TMS_latency:
            y_idx = np.arange(len(freqs)) + 0.5
            # subtle semi-transparent shading
            ax_2.fill_betweenx(
                y_idx, latency - t_half, latency + t_half,
                color='k', alpha=0.08, linewidth=0, zorder=5
            )
            # thinner, smoother dashed edges
            ax_2.plot(latency - t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            ax_2.plot(latency + t_half, y_idx, color='k', linestyle='--', linewidth=1, alpha=0.6, zorder=6)
            # clean central line
            ax_2.axvline(latency, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
    if tlim is not None:
        ax_2.set_xlim(tlim[0], tlim[1])
    # Create an inset on the left
    ax_inset = inset_axes(ax_2, width="10%", height="100%", loc='center left', 
                        bbox_to_anchor=(-0.15, 0, 1, 1),
                        bbox_transform=ax_2.transAxes, borderpad=0)

    ax_inset.plot(cond2_peak2_power, y_idx, color='red')  # plot power vs frequency
    peak_freq_idx = np.argmax(cond2_peak2_power[:9])
    ax_inset.axhline(y=peak_freq_idx + 0.5, color='red', linestyle='--')
    print("cond2 peak 2 frequency index:", peak_freq_idx)
    print("cond2 peak 2 frequency (Hz):", stream.p.freqs[peak_freq_idx])
    
    ax_inset.plot(cond2_peak1_power, y_idx, color='blue')  # plot power vs frequency
    peak_freq_idx = np.argmax(cond2_peak1_power[:9])
    ax_inset.axhline(y=peak_freq_idx + 0.5, color='blue', linestyle='--')
    print("cond2 peak 1 frequency index:", peak_freq_idx)
    print("cond2 peak 1 frequency (Hz):", stream.p.freqs[peak_freq_idx])
    
    # Match y-axis ticks and labels to main plot
    yticks = np.arange(stream.p.nFrequencies)[::4] + 0.5
    yticklabels = stream.p.freqs[::4]
    ax_inset.set_yticks(yticks)
    ax_inset.set_yticklabels(yticklabels)
    ax_inset.set_ylim(ax_2.get_ylim())
    ax_inset.set_xlabel('Power')
    ax_inset.set_xlim(-0.1,0.3)
    ax_inset.set_ylabel('')  # already labeled in main plot
    ax_inset.yaxis.set_tick_params(labelleft=False, labelright=True)
    ax_inset.yaxis.set_label_position("right")
    ax_inset.yaxis.tick_right()
    ax_inset.invert_xaxis()  # optional, looks nicer
    # Hide the top and right and left spines
    ax_inset.spines['top'].set_visible(False)
    ax_inset.spines['right'].set_visible(False)
    ax_inset.spines['left'].set_visible(False)
    # Keep only the bottom spine (x-axis)
    ax_inset.spines['bottom'].set_visible(True)
    ax_inset.yaxis.set_ticks([])  # remove y ticks for cleaner look

    # title and saving
    title = title+' %.2f to %.2fHz nBases %d'%(stream.p.freqs[0],stream.p.freqs[-1],stream.p.nBases)
    fig.suptitle(title)
    fig_file = stream.p.imaging_path+title.replace(' ','')+'.png'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    fig_file = stream.p.imaging_path+title.replace(' ','')+'.svg'
    fig.savefig(fig_file, facecolor='white', transparent=False)
    rect = fig.patch
    rect.set_facecolor('white')
    display(fig)
    fig.clf()
    close(fig)
    del fig
    
# plot time X frequency colormap for a single subject, across TMS latencies
def timeXfrequency_suj_latencies(title, stream, lpow_TMS_fct, TMS_onset_samples, tmin=-1500, tlim=None, vlim=None, baseline=None, COI=False, cmap=None):
    # same as timeXfrequency_suj_conds but for nine TMS latencies, easy to compare
    
    # separate into 9 TMS latency conditions
    latency_bins = np.linspace(25, 475, 10) #
    # Digitize assigns each onset to a bin index (1–9)
    bin_indices = np.digitize(TMS_onset_samples, latency_bins) - 1  # make it 0–8

    # Sanity check: print how many samples per bin
    for i in range(9):
        print(f"Bin {i}: {np.sum(bin_indices == i)} trials")
    
    # a list of arrays, each array shape (nFrequencies, nTrials_in_bin, nTimes)
    lpow_TMS_fct_bins = [lpow_TMS_fct[:, bin_indices == i, :] for i in range(9)]
    
    # --- Baseline correction (per bin) ---
    if baseline is not None:
        
        # --- Compute baseline indices ---
        time_vector = np.arange(lpow_TMS_fct_bins[0].shape[-1]) * stream.p.tdel + tmin
        baseline_idx = np.where((time_vector >= baseline[0]) & (time_vector <= baseline[1]))[0]
        
        spectrum_bins = []
        for arr in lpow_TMS_fct_bins:
            # mean over time indices within baseline window
            baseline_mean = np.nanmean(arr[:, :, baseline_idx], axis=2, keepdims=True)
            # subtract from full time course
            spectrum = arr - baseline_mean
            spectrum_bins.append(spectrum)
    else:
        spectrum_bins = lpow_TMS_fct_bins.copy()
            
    # --- Trial averaging ---
    mean_bins = [np.nanmean(arr, axis=1) for arr in spectrum_bins]  # list of (nFreqs, nTimes)

    if vlim is None:
        # Compute color limits across all bins
        vmin = min(m.min() for m in mean_bins)
        vmax = max(m.max() for m in mean_bins)
    else:
        vmin = vlim[0]
        vmax = vlim[1]

    # Define time edges
    n_times = mean_bins[0].shape[-1]
    t_edges = tmin + np.arange(n_times + 1) * stream.p.tdel  # length = n_times + 1

    # Define bin labels for titles
    bin_labels = [f"{int((latency_bins[i]+latency_bins[i+1]) / 2)} ms" for i in range(9)]
    
    # Define cone of influence parameters
    if COI: 
        freqs = np.array(stream.p.freqs)
        N_cycles = stream.p.N_cycles
        t_half = N_cycles / (2.0 * freqs) * 1000 # compute half-width (ms) for each frequency
    
    # Colormap setup
    if cmap is None:
        colormap = cm.jet
    else:
        colormap = cmap
    colormap.set_under('w')

    # --- Plotting ---
    fig, axes = plt.subplots(9, 1, figsize=(20, 45), constrained_layout=True)
    fig.suptitle(f"TMS Latency Effects on Time–Frequency Power ({stream.p.freqs[0]}–{stream.p.freqs[-1]} Hz)", fontsize=18)

    for i, ax in enumerate(axes):
        p = ax.pcolormesh(
            t_edges,
            np.arange(stream.p.nFrequencies + 1),
            mean_bins[i],
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            shading='auto',
            rasterized=True
        )
        ax.set_title(f"Bin {i+1}: {bin_labels[i]}", fontsize=12)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
        ax.set_yticklabels(stream.p.freqs[::4])
        ax.set_xlabel("Time (ms)")
        # add cone of influence if needed
        if COI:
            pulses = [0, 25]
            # center latency (bin midpoint)
            latency_center = int((latency_bins[i] + latency_bins[i+1]) / 2)
            # compute outer boundaries
            left_boundary  = latency_center + min(pulses) - t_half
            right_boundary = latency_center + max(pulses) + t_half
            y_idx = np.arange(len(freqs)) + 0.5
            # subtle semi-transparent shading between outer boundaries
            ax.fill_betweenx(
                y_idx,
                left_boundary,
                right_boundary,
                color='k',
                alpha=0.08,
                linewidth=0,
                zorder=5
            )
            # outer dashed edges only
            ax.plot(
                left_boundary, y_idx,
                color='k', linestyle='--',
                linewidth=1, alpha=0.6, zorder=6
            )
            ax.plot(
                right_boundary, y_idx,
                color='k', linestyle='--',
                linewidth=1, alpha=0.6, zorder=6
            )
            ax.axvline(latency_center + min(pulses), color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
            ax.axvline(latency_center + max(pulses), color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
            
        # optional: limit x-axis
        if 'tlim' in locals() and tlim is not None:
            ax.set_xlim(tlim[0], tlim[1])

    fig.colorbar(p, ax=axes.ravel().tolist(), shrink=0.6, label='Power')

    # Save figure
    title = title+' %.2f to %.2fHz nBases %d'%(stream.p.freqs[0],stream.p.freqs[-1],stream.p.nBases)
    png_file = 'Figures/'+title.replace(' ','')+'.png'
    svg_file = 'Figures/'+title.replace(' ','')+'.svg'
    print(svg_file)
    fig.savefig(png_file, facecolor='white', transparent=False, dpi=600)
    fig.savefig(svg_file, facecolor='white', transparent=False, dpi=600)

    plt.show()
    plt.close(fig)
    
def save_colorbar_png(vmin, vmax, cmap, filename, dpi=600):

    import matplotlib.pyplot as plt
    import matplotlib as mpl

    fig = plt.figure(figsize=(1.2, 6))
    ax = fig.add_axes([0.3, 0.05, 0.4, 0.9])

    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    cb = mpl.colorbar.ColorbarBase(
        ax,
        cmap=cmap,
        norm=norm,
        orientation='vertical'
    )

    ax.tick_params(labelsize=10)

    fig.savefig(
        filename,
        dpi=dpi,
        bbox_inches='tight',
        pad_inches=0
    )
    
    plt.show()
    plt.close(fig)

def save_timeXfrequency_suj_latencies_png(
    title,
    stream,
    lpow_TMS_fct,
    TMS_onset_samples,
    tmin=-1500,
    tlim=None,
    vlim=None,
    baseline=None,
    COI=False,
    cmap=None,
    dpi=600
):

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import cm

    # --- Separate into latency bins ---
    latency_bins = np.linspace(25, 475, 10)
    bin_indices = np.digitize(TMS_onset_samples, latency_bins) - 1

    for i in range(9):
        print(f"Bin {i}: {np.sum(bin_indices == i)} trials")

    lpow_TMS_fct_bins = [
        lpow_TMS_fct[:, bin_indices == i, :] for i in range(9)
    ]

    # --- Baseline correction ---
    if baseline is not None:

        time_vector = (
            np.arange(lpow_TMS_fct_bins[0].shape[-1]) * stream.p.tdel + tmin
        )

        baseline_idx = np.where(
            (time_vector >= baseline[0]) & (time_vector <= baseline[1])
        )[0]

        spectrum_bins = []

        for arr in lpow_TMS_fct_bins:

            baseline_mean = np.nanmean(
                arr[:, :, baseline_idx],
                axis=2,
                keepdims=True
            )

            spectrum = arr - baseline_mean
            spectrum_bins.append(spectrum)

    else:
        spectrum_bins = lpow_TMS_fct_bins.copy()

    # --- Trial averaging ---
    mean_bins = [
        np.nanmean(arr, axis=1) for arr in spectrum_bins
    ]

    # --- Color limits ---
    if vlim is None:
        vmin = min(m.min() for m in mean_bins)
        vmax = max(m.max() for m in mean_bins)
    else:
        vmin, vmax = vlim

    # --- Time edges ---
    n_times = mean_bins[0].shape[-1]
    t_edges = tmin + np.arange(n_times + 1) * stream.p.tdel
    
    # -- - Cone of influence parameters ---
    if COI:
        freqs = np.array(stream.p.freqs)
        N_cycles = stream.p.N_cycles
        t_half = N_cycles / (2.0 * freqs) * 1000

    # --- Colormap ---
    if cmap is None:
        colormap = cm.jet
    else:
        colormap = cmap
        
        
    save_colorbar_png(
        vmin,
        vmax,
        colormap,
        'Figures/' + title + "_colorbar.svg"
    )

    # --- Bin labels ---
    bin_labels = [
        f"{int((latency_bins[i] + latency_bins[i+1]) / 2)}ms"
        for i in range(9)
    ]

    # --- Save each bin ---
    for i in range(9):

        fig, ax = plt.subplots(figsize=(5, 1))

        ax.pcolormesh(
            t_edges,
            np.arange(stream.p.nFrequencies + 1),
            mean_bins[i],
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            shading="auto"
        )

        if tlim is not None:
            ax.set_xlim(tlim)
        
        # --- COI overlay ---
        if COI:

            pulses = [0, 25]

            latency_center = int(
                (latency_bins[i] + latency_bins[i+1]) / 2
            )

            left_boundary = latency_center + min(pulses) - t_half
            right_boundary = latency_center + max(pulses) + t_half

            y_idx = np.arange(len(freqs)) + 0.5

            ax.plot(
                left_boundary,
                y_idx,
                color="k",
                linestyle="--",
                linewidth=1,
                alpha=0.6,
                zorder=6
            )

            ax.plot(
                right_boundary,
                y_idx,
                color="k",
                linestyle="--",
                linewidth=1,
                alpha=0.6,
                zorder=6
            )

            ax.axvline(
                latency_center + min(pulses),
                color="k",
                linestyle="-",
                linewidth=1,
                alpha=0.7,
                zorder=7
            )

            ax.axvline(
                latency_center + max(pulses),
                color="k",
                linestyle="-",
                linewidth=1,
                alpha=0.7,
                zorder=7
            )

        # remove everything
        ax.axis("off")

        # remove margins
        plt.subplots_adjust(
            left=0, right=1,
            top=1, bottom=0
        )

        filename = (
            "Figures/" + title + f"_latency_{bin_labels[i]}.png"
        ).replace(" ", "")

        print(filename)

        fig.savefig(
            filename,
            dpi=dpi #,
            #bbox_inches="tight",
            #pad_inches=0
        )
        
        plt.show()
        plt.close(fig)
    
def shift_fct_to_TMSonset(data_fct, times, new_onset_samples, downsample):

    n_freq, n_trials, n_times = data_fct.shape
    onset_samples = np.round(new_onset_samples / downsample).astype(int)  # per-trial shifts (in samples)

    # compute max left/right cropping possible across trials
    min_shift = onset_samples.min()
    max_shift = onset_samples.max()

    # After shifting, usable samples are 
    new_len = n_times + min_shift - max_shift

    shifted_data_fct = np.zeros((n_freq, n_trials, new_len), dtype=data_fct.dtype)

    for tr in range(n_trials):
        shift = onset_samples[tr]
        # trial slice in original data
        tr_start = shift - min_shift
        tr_stop = tr_start + new_len
        shifted_data_fct[:, tr, :] = data_fct[:, tr, tr_start:tr_stop]

    # new time axis relative to stim onset
    new_times = (times - 50)[0:new_len]  # stim onset aligned

    return shifted_data_fct, new_times

def shift_fctb_to_TMSonset(data_fctb, times, new_onset_samples, downsample):

    n_freq, n_trials, n_times, n_bases = data_fctb.shape
    onset_samples = np.round(new_onset_samples / downsample).astype(int)  # per-trial shifts (in samples)

    # compute max left/right cropping possible across trials
    min_shift = onset_samples.min()
    max_shift = onset_samples.max()

    # After shifting, usable samples are 
    new_len = n_times + min_shift - max_shift

    shifted_data_fctb = np.zeros((n_freq, n_trials, new_len, n_bases), dtype=data_fctb.dtype)

    for tr in range(n_trials):
        shift = onset_samples[tr]
        # trial slice in original data
        tr_start = shift - min_shift
        tr_stop = tr_start + new_len
        shifted_data_fctb[:, tr, :, :] = data_fctb[:, tr, tr_start:tr_stop, :]

    # new time axis relative to stim onset
    new_times = (times - 50)[0:new_len]  # stim onset aligned

    return shifted_data_fctb, new_times

def plot_betas_over_time(betas, time_vector, freqs, freq_range=(4,7), time_range=(-1500,4500), 
                    bases_to_plot=[0,1,2,3], colors=['r','g','b','m'], ylabel='Beta Value', ylim=None, title=None):
    """
    Plot EEG beta values across trials with shaded error bars.
    
    Parameters
    ----------
    betas : ndarray
        4D array (nFreqs, nTrials, nSamples, nBases)
    time_vector : ndarray
        1D array of time points (ms)
    freqs : ndarray
        1D array of frequencies corresponding to betas
    freq_range : tuple
        (min_freq, max_freq) frequency range to select
    time_range : tuple
        (start_time, end_time) time range to slice
    bases_to_plot : list
        List of base indices to plot
    colors : list
        List of colors for each base
    ylabel : str
        Label for the y-axis
    title : str
        Plot title
    """
    
    # ----- Frequency selection -----
    freqs = np.array(freqs)
    freq_indices = np.where((freqs >= freq_range[0]) & (freqs <= freq_range[1]))[0]
    
    # Average across selected frequencies
    # Result shape: (nTrials, nSamples, nBases)
    data = betas[freq_indices, :, :, :].mean(axis=0)
    
    # ----- Time slice -----
    time_mask = (time_vector >= time_range[0]) & (time_vector <= time_range[1])
    time_slice = time_vector[time_mask]
    data_slice = data[:, time_mask, :]
    
    # ----- Compute statistics -----
    nTrials = data.shape[0]
    mean_data = data_slice.mean(axis=0)           # (nSamples, nBases)
    sem_data = data_slice.std(axis=0) / np.sqrt(nTrials)
    
    # ----- Plot -----
    plt.figure(figsize=(10,6))
    for i, b in enumerate(bases_to_plot):
        plt.plot(time_slice, mean_data[:, b], label=f'Base {b+1}', color=colors[i])
        plt.fill_between(time_slice,
                         mean_data[:, b] - sem_data[:, b],
                         mean_data[:, b] + sem_data[:, b],
                         color=colors[i],
                         alpha=0.3)
    
    plt.xlabel('Time (ms)')
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(ylim)
    else:
        plt.ylim(mean_data.min() - sem_data.max(), mean_data.max() + sem_data.max())
    if title is None:
        title = f'Betas Across Trials for Bases {bases_to_plot}'
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    
def plot_fit_and_betas_shared_time(
        fit_fct, betas_fctb, stream, time_vector, freqs,
        tmin, tlim=None, vlim=None,
        freq_range=(4,7), time_range=(-1500,4500),
        bases_to_plot=[0,1,2,3], colors=['r','g','b','m'],
        ylabel='Beta Value', betas_ylim=None,
        title="Time-Frequency Waveactivity and Betas Combined"):

    # -----------------------------------------------
    # Prepare fit_fct data (trial-average)
    # -----------------------------------------------
    mean_fct = fit_fct.mean(axis=1)  # (nFreqs, nTimes)

    # Set time edges for pcolormesh
    n_times = mean_fct.shape[-1]
    t_edges = tmin + np.arange(n_times+1) * stream.p.tdel

    # Color limits
    if vlim is None:
        vmin, vmax = mean_fct.min(), mean_fct.max()
    else:
        vmin, vmax = vlim

    # -----------------------------------------------
    # Prepare betas data
    # -----------------------------------------------
    freqs = np.array(freqs)
    freq_idx = np.where((freqs >= freq_range[0]) & (freqs <= freq_range[1]))[0]

    # Average across selected frequencies → (nTrials, nSamples, nBases)
    betas_data = betas_fctb[freq_idx].mean(axis=0)

    # Time slice
    time_mask = (time_vector >= time_range[0]) & (time_vector <= time_range[1])
    t_slice = time_vector[time_mask]
    betas_slice = betas_data[:, time_mask, :]

    nTrials = betas_slice.shape[0]
    mean_betas = betas_slice.mean(axis=0)
    sem_betas = betas_slice.std(axis=0) / np.sqrt(nTrials)

    # -----------------------------------------------
    # Create combined figure
    # -----------------------------------------------
    fig = plt.figure(figsize=(24,10))
    gs = GridSpec(2, 2, width_ratios=[40, 1], height_ratios=[2.5, 1.5])
    
    # -----------------------------------------------------
    # TOP PANEL — TIME × FREQUENCY COLOR PLOT
    # -----------------------------------------------------
    ax1 = fig.add_subplot(gs[0,0])

    cmap = cm.jet
    cmap.set_under('white')

    p = ax1.pcolormesh(
        t_edges,
        np.arange(stream.p.nFrequencies+1),
        mean_fct,
        cmap=cmap,
        vmin=vmin, vmax=vmax
    )

    ax1.axvline(0, color='k', linestyle='--', linewidth=1)

    ax1.set_ylabel("Frequency (Hz)")
    ax1.set_yticks(np.arange(stream.p.nFrequencies)[::4] + 0.5)
    ax1.set_yticklabels(stream.p.freqs[::4])
    xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 500)
    ax1.set_xticks(xtick_labels)
    ax1.set_xticklabels(xtick_labels)    

    fig.colorbar(p, cax=fig.add_subplot(gs[0,1]), label="Fit")

    # -----------------------------------------------------
    # BOTTOM PANEL — BETAS OVER TIME
    # -----------------------------------------------------
    ax2 = fig.add_subplot(gs[1,0], sharex=ax1)

    for i,b in enumerate(bases_to_plot):
        ax2.plot(t_slice, mean_betas[:, b], color=colors[i], label=f"Base {b+1}")
        ax2.fill_between(
            t_slice,
            mean_betas[:, b] - sem_betas[:, b],
            mean_betas[:, b] + sem_betas[:, b],
            alpha=0.3,
            color=colors[i]
        )

    ax2.axvline(0, color='k', linestyle='--', linewidth=1)
    ax2.set_xlabel("Time (ms)")
    ax1.set_xticks(xtick_labels)
    ax1.set_xticklabels(xtick_labels)
    ax2.set_ylabel(ylabel)
    ax2.legend()

    if betas_ylim:
        ax2.set_ylim(betas_ylim)

    ax2.grid(True, alpha=0.2)
    
    if tlim:
        ax1.set_xlim(tlim[0], tlim[1])
        ax2.set_xlim(tlim[0], tlim[1])

    plt.suptitle(title, fontsize=18)
    plt.show()
    
def plot_fit_betas_as_timeseries(
        times,
        fit_fct,
        betas_fctb,
        fit_ylim=(0.15, 0.35),
        basis_colors=('red', 'blue', 'green', 'orange'),
        title='Overall Fit and Betas over Time'
    ):
    
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Plot overall fit
    ax1.plot(times, fit_fct, color='black', linewidth=2, label='Overall fit')
    ax1.set_ylabel('Overall fit (R²)', color='black')
    ax1.set_ylim(*fit_ylim)
    ax1.tick_params(axis='y', labelcolor='black')

    # Second axis for basis fits
    ax2 = ax1.twinx()

    n_basis = betas_fctb.shape[1]
    for i in range(n_basis):
        color = basis_colors[i % len(basis_colors)]
        ax2.plot(times, betas_fctb[:, i], color=color, label=f'Basis {i+1}')

    ax2.set_ylabel('Basis contributions', color='gray')
    ax2.tick_params(axis='y', labelcolor='gray')

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    ax1.set_xlabel('Time (ms)')
    ax1.set_title(title)
    ax1.grid(True)

    plt.show()
    


#testing across frequencies, more than one frequency to be tested, trial-level testing for single subject, pairwise comparison
def crossfrequency_trialwise_pairwise(stream,condition_names,wave_measure,data1_fctb,data2_fctb,p=0.05,permutations=1000): #b are the dimensions distances are measured, resulting in one significance level
    subject = stream.p.sub_strings[stream.p.subj]
    output_file = 'pairwise_%s_%s_%.3fHz_to_%.3fHz_%s_vs_%s_p_%.2f_permutations_%d'%(subject,wave_measure,stream.p.freqs[0],stream.p.freqs[-1],condition_names[0],condition_names[1],p,permutations)
    sig_ft = np.zeros((data1_fctb.shape[0],data1_fctb.shape[2]),bool)
    frequencywise_cutoffs,pixelwise_cutoffs = permutation_test_over_frequencies_pairwise(stream,data1_fctb,data2_fctb,p=p,permutations=permutations)
    sig_ft = test_over_frequencies_pairwise(data1_fctb,data2_fctb,frequencywise_cutoffs,pixelwise_cutoffs)
    print('Saving',output_file+'.npy')
    np.save(stream.p.output_path+output_file+'.npy',sig_ft)
    return sig_ft

def permutation_test_over_frequencies_pairwise(stream,data1_fctb,data2_fctb,p,permutations):
    value_cutoff_index = int(permutations*(1-p))
    print(permutations,p,value_cutoff_index)
    data1_shape = data1_fctb.shape
    data2_shape = data2_fctb.shape
    perm_mean_distances = np.zeros((permutations,data1_shape[0],data1_shape[2])) #p,f,t
    rng = np.random.default_rng()
    for perm in range(permutations):
        print('.',end='')
        set1 = np.random.choice(np.arange(2),data1_shape[1],replace=True) + 1 #randomly choose (1,2) from either group to make permuted group1
        indexes11_c = np.random.choice(np.arange(data1_shape[1]),(set1==1).sum(),replace=True) #for choice==1, choose a random index from group1 to make up permuted group1
        indexes12_c = np.random.choice(np.arange(data2_shape[1]),(set1==2).sum(),replace=True) #for choice==2, choose a random index from group2 to make up permuted group1
        permuted1_fctb = np.concatenate((data1_fctb[:,indexes11_c,:,:],data2_fctb[:,indexes12_c,:,:]),axis=1)
        set2 = np.random.choice(np.arange(2),data2_shape[1],replace=True) + 1 #randomly choose (1,2) from either group to make permuted group2
        indexes21_c = np.random.choice(np.arange(data1_shape[1]),(set2==1).sum(),replace=True) #for choice==1, choose a random index from group1 to make up permuted group2
        indexes22_c = np.random.choice(np.arange(data2_shape[1]),(set2==2).sum(),replace=True) #for choice==2, choose a random index from group2 to make up permuted group2
        permuted2_fctb = np.concatenate((data1_fctb[:,indexes21_c,:,:],data2_fctb[:,indexes22_c,:,:]),axis=1)
        mean_distances = np.linalg.norm(permuted1_fctb.mean(1)-permuted2_fctb.mean(1),axis=-1) #find the difference between the means of the two permuted groups; at each frequency and time but through dimensions b
        perm_mean_distances[perm,:,:] = mean_distances
    print()
    #eval(mp('perm_mean_distances'))
    argsorted_distances = perm_mean_distances.argsort(0)
    distances_indexes = np.mgrid[0:permutations,0:data1_shape[0],0:data1_shape[2]] #p,f,t
    sorted_distances = perm_mean_distances[argsorted_distances,distances_indexes[1],distances_indexes[2]]
    pixelwise_cutoffs = sorted_distances[value_cutoff_index,:,:] #cut-off at each frequency, time
    over_threshold = perm_mean_distances-pixelwise_cutoffs #permutation,frequency,time; positive values are in a hill
    blobs = np.array(over_threshold>0.0)
    #eval(mp('blobs'))
    #find p-hills above threshold, their sizes and find frequency for the maximum of each p-hill
    sizes = {}
    for fr in range(stream.p.nFrequencies): sizes[fr] = []
    for B,H in zip(blobs,over_threshold): #per permutation
        print('.',end='')
        blob_labels = measure.label(B,background=0)
        for bl in range(1,np.max(blob_labels)):
            this_blob = np.array(blob_labels==bl) #boolean
            size = this_blob.sum()
            height = H[this_blob].max()
            hblob = np.copy(H)
            hblob[~this_blob] = 0.0
            fmax,tmax = np.where(hblob==height)
            sizes[fmax[0]] += [size]
    print()
    #find the incidence threshold
    bonferroni = p/stream.p.nFrequencies
    incidence_threshold = int(np.floor(permutations*bonferroni))-1 #best to choose a number of permutations so this falls on the jth index, and not just before e.g. #1020*(0.05/17) = 3
    print(incidence_threshold)
    if incidence_threshold<0: return None #can only arise for very low number of permutations or very high bonferroni corrected p
    #order the p-hill sizes and find size thresholds for each frequency
    frequencywise_cutoffs = []
    for fr in range(stream.p.nFrequencies): 
        asizes = np.array(sizes[fr])
        argsorted_sizes = asizes.argsort(0)[::-1] #max to min
        sorted_sizes = asizes[argsorted_sizes]
        # replace the following line to avoid index error
        #frequencywise_cutoffs += [sorted_sizes[incidence_threshold]]
        if len(sorted_sizes) > incidence_threshold:
            frequencywise_cutoffs += [sorted_sizes[incidence_threshold]]
        else:
            frequencywise_cutoffs += [0]
    frequencywise_cutoffs = np.array(frequencywise_cutoffs)
    return frequencywise_cutoffs,pixelwise_cutoffs

def test_over_frequencies_pairwise(data1_fctb,data2_fctb,frequencywise_cutoffs,pixelwise_cutoffs):
    mean_distances = np.linalg.norm(data1_fctb.mean(1)-data2_fctb.mean(1),axis=-1) #frequency,time
    #eval(mp('mean_distances'))
    over_threshold = mean_distances-pixelwise_cutoffs #frequency,time; positive values are in a hill
    blobs = np.array(over_threshold>0.0)
    #eval(mp('blobs'))
    #find p-hills above threshold, their sizes and whether they are above frequencywise cutoff
    blob_labels = measure.label(blobs,background=0)
    sig_ft = np.zeros((data1_fctb.shape[0],data1_fctb.shape[2]),bool)
    for bl in range(1,np.max(blob_labels)):
        this_blob = np.array(blob_labels==bl)
        size = this_blob.sum()
        height = over_threshold[this_blob].max()
        hblob = np.copy(over_threshold)
        hblob[~this_blob] = 0.0
        fmax,tmax = np.where(hblob==height)
        if size>=frequencywise_cutoffs[fmax[0]]: sig_ft = np.logical_or(sig_ft,this_blob)
    return sig_ft

