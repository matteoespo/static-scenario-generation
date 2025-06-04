from pyntcloud import PyntCloud 
import numpy as np
from mpl_toolkits.mplot3d import Axes3D 
import matplotlib.pyplot as plt 
import pandas as pd
import os
import sys
import pdb

pcd1 = PyntCloud.from_file("highdef_campus.pcd")
output_dir = "./detected_edge/"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    
k_n_values = [20, 50, 100]  # Test different values for number of neighbors
thresh_values = [0.03, 0.05, 0.1]  # Test different sigma thresholds

for k_n in k_n_values:
    for thresh in thresh_values:
        print(f"Running with k_n={k_n}, thresh={thresh}")
        
        pcd1 = PyntCloud.from_file("highdef_campus.pcd")
        output_dir = "./detected_edge/"
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        pcd_np = np.zeros((len(pcd1.points),6))
        
        # find neighbors
        kdtree_id = pcd1.add_structure("kdtree")
        k_neighbors = pcd1.get_neighbors(k=k_n, kdtree=kdtree_id) 
        
        # calculate eigenvalues
        ev = pcd1.add_scalar_field("eigen_values", k_neighbors=k_neighbors)
        
        x = pcd1.points['x'].values 
        y = pcd1.points['y'].values 
        z = pcd1.points['z'].values 
        
        e1 = pcd1.points['e3('+str(k_n+1)+')'].values
        e2 = pcd1.points['e2('+str(k_n+1)+')'].values
        e3 = pcd1.points['e1('+str(k_n+1)+')'].values
        
        sum_eg = np.add(np.add(e1,e2),e3)
        sigma = np.divide(e1,sum_eg)
        sigma_value = sigma

        # visualize the edges
        sigma = sigma > thresh
        
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
        img = ax.scatter(x, y, z, c=sigma, cmap='jet')
        
        fig.colorbar(img) 
        plt.show() 
        
        # Save the edges and point cloud
        thresh_min = sigma_value < thresh
        sigma_value[thresh_min] = 0
        thresh_max = sigma_value > thresh
        sigma_value[thresh_max] = 255

        pcd_np[:,0] = x
        pcd_np[:,1] = y
        pcd_np[:,2] = z
        pcd_np[:,3] = sigma_value

        edge_np = np.delete(pcd_np, np.where(pcd_np[:,3] == 0), axis=0) 

        clmns = ['x','y','z','red','green','blue']
        pcd_pd = pd.DataFrame(data=pcd_np,columns=clmns)
        pcd_pd['red'] = sigma_value.astype(np.uint8)

        # Save results
        pcd_points = PyntCloud(pcd_pd)
        edge_points = PyntCloud(pd.DataFrame(data=edge_np,columns=clmns))

        PyntCloud.to_file(pcd_points, output_dir + f'pointcloud_edges_k{str(k_n)}_thresh{str(thresh)}.ply')
        PyntCloud.to_file(edge_points, output_dir + f'edges_k{str(k_n)}_thresh{str(thresh)}.ply')