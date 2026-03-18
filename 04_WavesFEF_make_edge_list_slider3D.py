# -*- coding: utf-8 -*-
"""
04_WavesFEF_make_edge_list_slider3D.py

Created on Thu Nov 27 17:05:29 2014

@author: u0091004
"""

"""
given a set of cartesian coordinates the file compute Dalaunay triangulation,
returns a list of unique edges and visualize them on a 3D map. Moving the
slider is possible to adjust the edgelist according to the needs.
Length correspond to the length of the edges while area to the area of the
triangle computed in the triangulation.
Reset button returns the edgelist in the initial condition of area and length.
Save button save the data in the location specified in the output_path and
closes the figure

"""
from numpy import *
from scipy.spatial import Delaunay, ConvexHull
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
plt.matplotlib.use('tkagg')
from matplotlib.widgets import Slider, Button, RadioButtons
import time
import sys
import csv


def triarea(A, B, C):
    from numpy.linalg import det
    return 0.5*sqrt(det([[A[0],B[0],C[0]],[A[1],B[1],C[1]],[1.,1.,1.]])**2 +
                    det([[A[1],B[1],C[1]],[A[2],B[2],C[2]],[1.,1.,1.]])**2 +
                    det([[A[2],B[2],C[2]],[A[0],B[0],C[0]],[1.,1.,1.]])**2)

def project_coord_on_sphere(vs):
    Mvs = sqrt((vs**2).sum(1))
    vs = (1.0/Mvs[:,None])*vs
    return vs

# returns a list of unique edges
def unique (triangles, points, Ar, Le,nEdges):
    edgesraw = -ones((nEdges,2),int)
    unique_edge = 0
    #loop through triangles
    for a, b, c in triangles:
        if (a!=-1 and b!=-1 and c!=-1):
            area = triarea(points[a], points[b], points[c])
            dists = array([sqrt(sum((points[a]-points[b])**2)), sqrt(sum((points[b]-points[c])**2)), sqrt(sum((points[c]-points[a])**2)) ])
            print(area,dists)
            if area > Ar and all(dists < Le): #want to include only areas > Ar and lengths < Le
                abExists = 0
                bcExists = 0
                caExists =0
                #check if tri exists in edgelist
                for D, E in edgesraw:
                    if (a==D and b==E) or (b==D and a==E):
                        abExists = 1
                    if (b==D and c==E) or (c==D and b==E):
                        bcExists = 1
                    if (c==D and a==E) or (a==D and c==E):
                        caExists = 1
                        #add tri to edgelist
                if abExists == 0:
                    edgesraw[unique_edge] = [a,b]
                    unique_edge +=1
                if bcExists == 0:
                    edgesraw[unique_edge] = [b,c]
                    unique_edge +=1
                if caExists == 0:
                    edgesraw[unique_edge] = [c,a]
                    unique_edge +=1
            edgelist = edgesraw[0:unique_edge]
    return edgelist, unique_edge

# recalculate edges and update plot
def edge_list_slider(fb,el,nSensors,nEdges,Ar0,Le0):
    global edgelist, unique_edge
    def update(val):
        global edgelist, unique_edge
        p = []
        temp = []
        Ar = sArea.val
        Le = sLength.val
        if dataset=='subset':
            edgelist, unique_edge = unique(triangles, vs[subset], Ar, Le, nEdges)
        else:
            edgelist, unique_edge = unique(triangles, vs, Ar, Le, nEdges)
        for art in list(ax.lines): art.remove()
        for i in range (unique_edge):
            for index in edgelist[i]:
                if dataset=='subset':
                    temp.append(vs[subset[index]])
                elif dataset=='all':
                    temp.append(vs[index])
            p.append(temp)
            temp = []
            X, Y, Z = zip(p[i][0],p[i][1])
            line, = ax.plot(X,Y,Z,'b')
        ax2.clear()
        ax2.text(0.4, 0.5, len(edgelist), fontsize = 20)
        fig.canvas.draw_idle()
    #    plt.draw()
        print(len(edgelist))

    def reset(event):
        sArea.reset()
        sLength.reset()

    def save(event):
        with open(el, 'w') as csvfile:
            csvwriter = csv.writer(csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
            for item in edgelist:
                print(item)
                csvwriter.writerow(item)

    ##Spherical to xyz transformation:
    ##The r = 1 line gets mapped to x = sin(theta)*cos(phi), y = sin(theta)*sin(phi), z = cos(phi)
    # plt.close('all')
    # calculates the area of the triangle defined by 3 points
    print('Loading basis functions from', fb)
    header = open(fb).readline().strip().split(',')
    #data2fb = loadtxt(fb,skiprows=1,usecols=range(0,nSensors),delimiter=',')
    data2fb = loadtxt(fb,skiprows=1,delimiter=',')
    channels = list(header)
    print('fb shape', data2fb.shape)
    vs = c_[data2fb[2,:], data2fb[0,:], data2fb[1,:]]    # x, y, z
    vs = project_coord_on_sphere(vs)
    #select if you want to use all the site or a subset
    #dataset = 'subset'
    dataset = 'all'
    Ar, Le = Ar0, Le0
    #select a particular subset for the triangulation (e.g. right emisphere)
    if dataset=='subset':
        new = vs.transpose(1,0)
        subset = where(new[0]<-0.03)  # e.g. select all the sites with x<0
        subset = subset[0]
        mid = where(new[0][subset]>-0.05)
        correct = subset[mid[0]]
        # with new[0] a condition on x is selected with new[1] on y with new[2] on z
        hull = ConvexHull(vs[subset])
    else:
        hull = ConvexHull(vs)
    triangles = hull.simplices
    if dataset=='subset':
        edgelist, unique_edge = unique(triangles, vs[subset], Ar0, Le0, nEdges)
    else:
        edgelist, unique_edge = unique(triangles, vs, Ar0, Le0, nEdges)
    print(len(edgelist))
    #save the initial edges
    # with open(el, 'w') as csvfile:
        # csvwriter = csv.writer(csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
        # for item in edgelist:
            # print(item)
            # csvwriter.writerow(item)
    ##PLOTTING
    fig = plt.figure(figsize=(20,20))
    rect = [0.15, 0.15, 0.78, 0.8]
    ax = fig.add_axes(rect, projection='3d')
    # ax.autoscale(enable = True)
    #######################################################
    # adjust the axes limits according to dataset used for better visualization
    max_ax, min_ax = vs.max(0), vs.min(0)
    for i in range(len(max_ax)):
        if max_ax[i]<0:
            max_ax[i] = max_ax[i]-(max_ax[i]*1.2-max_ax[i])
        else:
            max_ax[i] = max_ax[i]*1.2
    for i in range(len(min_ax)):
        if min_ax[i]>0:
            min_ax[i] = min_ax[i]+(min_ax[i]*1.2-min_ax[i])
        else:
            min_ax[i] = min_ax[i]*1.2
    axes_lim = [min_ax, max_ax]
    ax.set_xlim(axes_lim[0][0], axes_lim[1][0])
    ax.set_ylim(axes_lim[0][1], axes_lim[1][1])
    ax.set_zlim(axes_lim[0][2], axes_lim[1][2])

    #######################################################
    # INITIALIZATION OF THE PLOT
    # plot the edges
    p = []
    temp = []
    if dataset=='subset':
        for i in range (unique_edge):
            for index in edgelist[i]:
                temp.append(vs[subset[index]])
            p.append(temp)
            temp = []
            X, Y, Z = zip(p[i][0],p[i][1])
    #        ax1.plot_trisurf(z, x, y)
            line, = ax.plot(X, Y, Z,'b')
    else:
        for i in range (unique_edge):
            for index in edgelist[i]:
                temp.append(vs[index])
            p.append(temp)
            temp = []
            X, Y, Z = zip(p[i][0],p[i][1])
            line, = ax.plot(X, Y, Z,'b')
    ax.scatter(vs.transpose(1,0)[0], vs.transpose(1,0)[1], vs.transpose(1,0)[2])
    for i in range (len(channels)):
        ax.text(vs[i][0], vs[i][1], vs[i][2], channels[i])
    fig.gca().invert_xaxis()
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ########################################### EDGE COUNTER
    quad = [0.8, 0.85, 0.1, 0.1]
    ax2 = fig.add_axes(quad)
    number = ax2.text(0.4,0.5,unique_edge, fontsize = 20)
    ax2.set_frame_on(False)
    ax2.get_yaxis().set_visible(False)
    ax2.get_xaxis().set_visible(False)
    ########################################### AREA AND LENGHT SELECTION SLIDERS
    axcolor = 'lightgoldenrodyellow'
    axArea = plt.axes([0.25, 0.05, 0.65, 0.03], facecolor=axcolor)
    axLength  = plt.axes([0.25, 0.10, 0.65, 0.03], facecolor=axcolor)
    sArea = Slider(axArea, 'Area', 0.1*Ar0, 5.0*Ar0, valinit=Ar0)
    sLength = Slider(axLength, 'Length', 0.1*Le0, 5.0*Le0, valinit=Le0)
    resetax = plt.axes([0.025, 0.035, 0.1, 0.04])
    button = Button(resetax, 'Reset', color=axcolor, hovercolor='0.975')
    button.on_clicked(reset)
    ########################################### SAVE BUTTON
    #    plt.close()
    doneax = plt.axes([0.025, 0.09, 0.1, 0.04])
    button2 = Button(doneax, 'Save', color=axcolor, hovercolor='0.975')
    button2.on_clicked(save)
    #plt.interactive(True)
    # print(isinteractive())
    sArea.on_changed(update)
    sLength.on_changed(update)
    plt.show()
    #print(edgelist)
    #print(unique_edge)

if __name__ == "__main__":
    fb = sys.argv[1]
    el = sys.argv[2]
    nSensors = int(sys.argv[3])
    nEdges = int(sys.argv[4])
    Ar0 = float(sys.argv[5])
    Le0 = float(sys.argv[6])
    edge_list_slider(fb,el,nSensors,nEdges,Ar0,Le0)
