
####functions called####
def triarea(A, B, C):
    from numpy.linalg import det
    from numpy import sqrt
    return 0.5*sqrt(det([[A[0],B[0],C[0]],[A[1],B[1],C[1]],[1.,1.,1.]])**2 + 
                    det([[A[1],B[1],C[1]],[A[2],B[2],C[2]],[1.,1.,1.]])**2 + 
                    det([[A[2],B[2],C[2]],[A[0],B[0],C[0]],[1.,1.,1.]])**2)

# try to use the C-version
from ctypes import cdll
try: _ud = cdll.cunwrapping
except: _ud = None
if _ud and 0:
    def PhaseSpread(unit_period, edgelist):
        from numpy import empty, argsort
        from ctypes import c_long, c_double, byref
        print('phasespread unit_period',unit_period.min(),unit_period.max())
        phase_diff = -((unit_period[edgelist[:,1]] - unit_period[edgelist[:,0]] + 0.5)%1.0 - 0.5)
        sort_phase_diff = argsort(abs(phase_diff))
        N = len(unit_period)
        Ne = c_long(edgelist.shape[0])
        unwrapped_data = empty((N,), 'f8')
        err = c_double(0.0)
        _ud.phase_spread(c_long(N), unit_period.ctypes,
                         Ne, edgelist.ctypes, 
                         phase_diff.ctypes, sort_phase_diff.ctypes,
                         unwrapped_data.ctypes, byref(err))
        unwrapped_data = unwrapped_data-min(unwrapped_data)
        # print(err.value)
        return max(unwrapped_data), unwrapped_data
else:
    def PhaseSpread(unit_period, edgelist):
        from numpy import argsort, abs, zeros, ones, c_, fabs
        #unwrap the nodes from lowest magnitude edge to highest magnitude edge
        
        nElectrodes = len(unit_period)
        phase_diff = -( (unit_period[edgelist[:,1]] - unit_period[edgelist[:,0]] + 0.5)%1.0 - 0.5 )
        abs_phase_diff = abs(phase_diff)
        sort_phase_diff = argsort(abs_phase_diff)
        
        unwrapped_data = -100*ones((nElectrodes), 'f8')
        nodegroup = -ones((nElectrodes), 'i4')
        errors = []
        
        #for the first edge
        s = sort_phase_diff[0]
        D, E = edgelist[s]
        unwrapped_data[[D, E]] = 0.0, -phase_diff[s]
        nodegroup[[D, E]] = 0
        
        group = 1
        for s in sort_phase_diff[1:]:
            D, E = edgelist[s]
            # print('DE', D, E, unwrapped_data[D], unwrapped_data[E])
            if unwrapped_data[D] == -100:
                if unwrapped_data[E] == -100:  # unwrapped_data[D] == -100 and unwrapped_data[E] == -100:
                    unwrapped_data[D] = 0.0
                    unwrapped_data[E] = -phase_diff[s]
                    nodegroup[D] = group
                    nodegroup[E] = group
                    group += 1
                else: # unwrapped_data[D] == -100 and unwrapped_data[E] != -100:
                    unwrapped_data[D] = unwrapped_data[E] + phase_diff[s]
                    nodegroup[D] = nodegroup[E]
            else:
                if unwrapped_data[E] == -100: # unwrapped_data[D] != -100 and unwrapped_data[E] == -100:
                    unwrapped_data[E] = unwrapped_data[D] - phase_diff[s]
                    nodegroup[E] = nodegroup[D]
                else: # unwrapped_data[D] != -100 and unwrapped_data[E] != -100:
                    # assign an error
                    if nodegroup[D] == nodegroup[E]:
                        errors.append(unwrapped_data[D] - unwrapped_data[E] - phase_diff[s])
                    #harmonize the two groups
                    elif nodegroup[D] != nodegroup[E]:
                        harmonize_to_this_group = nodegroup[D]
                        harmonize_from_this_group = nodegroup[E]
                        #calculate the correction
                        correction = unwrapped_data[D]-unwrapped_data[E]-phase_diff[s]
                        for l in range(nElectrodes):
                            if nodegroup[l] == harmonize_from_this_group:
                                #correction group associated with E
                                unwrapped_data[l] = unwrapped_data[l]+correction
                                #assign both groups to the same node group
                                nodegroup[l] = harmonize_to_this_group
    
        #print(sum(abs(errors)))
        unwrapped_data = unwrapped_data-min(unwrapped_data)
        #return unwrapped_data and phase leading electrode
        return max(unwrapped_data),fabs(phase_diff).max(),unwrapped_data



def make_edgelist(vs, tri):
    from numpy import zeros, array, sqrt, where, triu, logical_or, sum
    # make list of unique edges
    # loop through tri, write un[A,B]=1 is there is a connection between A and B,
    # otherwise leave 0
    un = zeros((len(vs), len(vs)), 'bool')
    for a, b, c in tri.T:
        if a!=-1 and b!=-1 and c!=-1:
            area = triarea(vs[a], vs[b], vs[c])
            dists = array([sqrt(sum((vs[a]-vs[b])**2)), sqrt(sum((vs[b]-vs[c])**2)), sqrt(sum((vs[c]-vs[a])**2)) ])
            if area < 8.0 and all(dists < 4.5):
                un[a, b] = un[b, c] = un[a, c] = 1
    
    # the "un" matrix now has 1 wher connection exists un[7, 12] = 1 means that
    # the edges 7 and 12 are connected.
    # the following line will do logical OR on matrix and it's transpose to make 
    # it symmetric, then we take the upper triangle without the diagonal to get 
    # the indices 
    edgelist = array(where(triu(logical_or(un,un.T), 1))).T
    return edgelist

# if imported as module export the following functions
__all__ = ['PhaseSpread', 'make_edgelist']

