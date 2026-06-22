# Filtered CMapDataset

This dataset is a filtered version based on the original [CMapDataset](https://github.com/tengyu-liu/GenDexGrasp) proposed by GenDexGrasp. The filtering process used to create this new dataset is detailed in Appendix D.2 in [$\mathcal{D(R,O)}$ Grasp](https://arxiv.org/pdf/2410.01702).

# Dataset Format

- `cmap_dataset.pt`: metadata format is `(q, object_name, robot_name)`, removing the heatmap.
- `cmap_dataset_heatmap`: metadata format is `(heatmap, q, object_name, robot_name)` following the original format, generating heatmap based on the method proposed by GenDexGrasp.

# Citation

If you find this dataset useful in your work, please cite [our paper](https://arxiv.org/abs/2410.01702):

```
@article{wei2024dro,
    title={D(R, O) Grasp: A Unified Representation of Robot and Object Interaction for Cross-Embodiment Dexterous Grasping},
    author={Wei, Zhenyu and Xu, Zhixuan and Guo, Jingxiang and Hou, Yiwen and Gao, Chongkai and Cai, Zhehao and Luo, Jiayu and Shao, Lin},
    journal={arXiv preprint arXiv:2410.01702},
    year={2024}
}
```

# Dataset Info

## Original: 50802 grasps

|        Object Name        | Allegro  |  Barrett  | Ezgripper | Robotiq_3finger | Shadowhand |
| :-----------------------: | :------: | :-------: | :-------: | :-------------: | :--------: |
|         **Total**         | **8082** | **11600** | **9723**  |    **10422**    | **10975**  |
|   contactdb+alarm_clock   |   200    |    200    |    200    |       200       |    200     |
|      contactdb+apple      |   200    |    200    |    200    |       200       |    200     |
|     contactdb+banana      |   200    |    200    |    200    |       200       |    200     |
|   contactdb+binoculars    |   200    |    200    |    200    |       200       |    200     |
|     contactdb+camera      |   200    |    200    |    200    |       200       |    200     |
|   contactdb+cell_phone    |   200    |    200    |    200    |       200       |    200     |
|   contactdb+cube_large    |    40    |    200    |     0     |       200       |     3      |
|   contactdb+cube_medium   |   200    |    200    |    11     |       200       |    200     |
|   contactdb+cube_small    |          |    200    |    200    |       200       |    200     |
| contactdb+cylinder_large  |          |    200    |     0     |       200       |    200     |
| contactdb+cylinder_medium |          |    200    |    42     |       200       |    200     |
| contactdb+cylinder_small  |          |    200    |    200    |       200       |    200     |
|    contactdb+door_knob    |          |    200    |    200    |       200       |    200     |
|    contactdb+elephant     |          |    200    |    200    |       200       |    200     |
|   contactdb+flashlight    |          |    200    |    200    |       200       |    200     |
|     contactdb+hammer      |   200    |    200    |    200    |       200       |    200     |
|   contactdb+light_bulb    |          |    200    |    200    |       200       |    200     |
|      contactdb+mouse      |   200    |    200    |    200    |       200       |    200     |
|   contactdb+piggy_bank    |   200    |    200    |    200    |       200       |    200     |
|  contactdb+ps_controller  |   200    |    200    |    200    |       200       |    200     |
|  contactdb+pyramid_large  |   200    |    200    |    200    |       200       |    200     |
| contactdb+pyramid_medium  |   200    |    200    |    200    |       200       |    200     |
|  contactdb+pyramid_small  |   200    |    200    |    200    |       200       |    200     |
|   contactdb+rubber_duck   |   200    |    200    |    200    |       200       |    200     |
| contactdb+stanford_bunny  |          |    200    |    200    |       200       |    200     |
|     contactdb+stapler     |          |    200    |    200    |       200       |    200     |
|   contactdb+toothpaste    |          |    200    |    200    |       200       |    200     |
|   contactdb+torus_large   |          |    200    |    200    |       200       |    200     |
|  contactdb+torus_medium   |          |    200    |    200    |       200       |    200     |
|   contactdb+torus_small   |          |    200    |    200    |       200       |    200     |
|      contactdb+train      |          |    200    |    200    |       200       |    200     |
|  contactdb+water_bottle   |          |    200    |    200    |       200       |    200     |
|       ycb+baseball        |   200    |    200    |    200    |        6        |    200     |
|    ycb+bleach_cleanser    |   200    |    200    |    200    |       200       |    200     |
|      ycb+cracker_box      |    42    |    200    |     0     |       36        |     0      |
|      ycb+foam_brick       |   200    |    200    |    200    |       200       |    200     |
|      ycb+gelatin_box      |   200    |    200    |    157    |       200       |    200     |
|        ycb+hammer         |   200    |    200    |    200    |       200       |    200     |
|         ycb+lemon         |   200    |    200    |    200    |       18        |    200     |
|    ycb+master_chef_can    |   200    |    200    |     0     |       200       |    200     |
|   ycb+mini_soccer_ball    |   200    |    200    |     0     |       200       |     86     |
|    ycb+mustard_bottle     |   200    |    200    |    200    |       200       |    200     |
|        ycb+orange         |   200    |    200    |    200    |       18        |    200     |
|         ycb+peach         |   200    |    200    |    200    |       10        |    200     |
|         ycb+pear          |   200    |    200    |    200    |       200       |    200     |
|     ycb+pitcher_base      |   200    |    200    |    200    |       200       |    200     |
|         ycb+plum          |   200    |    200    |    200    |       33        |    200     |
|    ycb+potted_meat_can    |   200    |    200    |    83     |       200       |    200     |
|      ycb+power_drill      |   200    |    200    |    200    |       200       |    200     |
|      ycb+pudding_box      |   200    |    200    |    95     |       200       |    200     |
|      ycb+rubiks_cube      |   200    |    200    |    200    |       200       |    200     |
|        ycb+sponge         |   200    |    200    |    200    |       200       |    200     |
|      ycb+strawberry       |   200    |    200    |    200    |       101       |    200     |
|       ycb+sugar_box       |   200    |    200    |    135    |       200       |    200     |
|    ycb+tomato_soup_can    |   200    |    200    |    200    |       200       |    200     |
|     ycb+toy_airplane      |   200    |    200    |    200    |       200       |    200     |
|     ycb+tuna_fish_can     |   200    |    200    |    200    |       200       |    200     |
|      ycb+wood_block       |   200    |    200    |     0     |       200       |     86     |

## Filtered: 24764 grasps

|        Object Name        | Allegro  | Barrett  | Ezgripper | Robotiq_3finger | Shadowhand |
| :-----------------------: | :------: | :------: | :-------: | :-------------: | :--------: |
|         **Total**         | **4812** | **7834** | **6073**  |     **864**     |  **5181**  |
|   contactdb+alarm_clock   |   103    |   167    |    83     |       31        |     72     |
|      contactdb+apple      |   181    |   176    |    195    |        8        |    173     |
|     contactdb+banana      |    83    |   102    |    50     |       18        |     51     |
|   contactdb+binoculars    |   113    |   158    |    110    |       33        |     80     |
|     contactdb+camera      |   133    |   164    |    178    |       31        |    109     |
|   contactdb+cell_phone    |   106    |    78    |    110    |       11        |     94     |
|   contactdb+cube_large    |    23    |   191    |     0     |       10        |     2      |
|   contactdb+cube_medium   |   127    |   165    |     2     |       19        |    102     |
|   contactdb+cube_small    |    0     |   100    |    186    |       12        |    128     |
| contactdb+cylinder_large  |    0     |   162    |     0     |        1        |     94     |
| contactdb+cylinder_medium |    0     |   161    |    41     |       26        |    114     |
| contactdb+cylinder_small  |    0     |    74    |    114    |        9        |    130     |
|    contactdb+door_knob    |    0     |   143    |    98     |       31        |    102     |
|    contactdb+elephant     |    0     |   146    |    83     |       31        |     64     |
|   contactdb+flashlight    |    0     |    55    |    91     |       17        |     69     |
|     contactdb+hammer      |    54    |    76    |    45     |       26        |     36     |
|   contactdb+light_bulb    |    0     |   163    |    122    |       16        |    115     |
|      contactdb+mouse      |   155    |   166    |    175    |       26        |    125     |
|   contactdb+piggy_bank    |   102    |   139    |    65     |       28        |     50     |
|  contactdb+ps_controller  |    85    |   140    |    46     |       16        |     96     |
|  contactdb+pyramid_large  |   104    |   155    |    123    |       31        |     75     |
| contactdb+pyramid_medium  |   106    |   145    |    149    |        8        |    110     |
|  contactdb+pyramid_small  |    87    |    46    |    88     |       18        |     75     |
|   contactdb+rubber_duck   |   161    |   164    |    143    |       15        |    114     |
| contactdb+stanford_bunny  |    0     |   139    |    49     |       24        |     39     |
|     contactdb+stapler     |    0     |    68    |    109    |       19        |     93     |
|   contactdb+toothpaste    |    0     |    63    |    63     |       15        |     56     |
|   contactdb+torus_large   |    0     |   177    |    131    |       16        |    112     |
|  contactdb+torus_medium   |    0     |   170    |    130    |        8        |    104     |
|   contactdb+torus_small   |    0     |    13    |    31     |        9        |     25     |
|      contactdb+train      |    0     |   152    |    120    |       28        |    107     |
|  contactdb+water_bottle   |    0     |   161    |    199    |       23        |    100     |
|       ycb+baseball        |   180    |   171    |    200    |        0        |    157     |
|    ycb+bleach_cleanser    |   108    |   160    |    145    |        6        |     82     |
|      ycb+cracker_box      |    16    |   172    |     0     |        1        |     0      |
|      ycb+foam_brick       |   147    |   164    |    194    |       12        |    122     |
|      ycb+gelatin_box      |   137    |   175    |    150    |        9        |    104     |
|        ycb+hammer         |    41    |   110    |    17     |       13        |     26     |
|         ycb+lemon         |   160    |   136    |    200    |        1        |    172     |
|    ycb+master_chef_can    |    94    |   135    |     0     |        1        |     60     |
|   ycb+mini_soccer_ball    |   184    |    65    |     0     |       32        |     55     |
|    ycb+mustard_bottle     |   115    |   155    |    186    |       14        |     92     |
|        ycb+orange         |   185    |   170    |    200    |        0        |    159     |
|         ycb+peach         |   171    |   140    |    200    |        0        |    161     |
|         ycb+pear          |   169    |   177    |    180    |        7        |    138     |
|     ycb+pitcher_base      |    34    |   114    |     2     |        5        |     6      |
|         ycb+plum          |   159    |   146    |    198    |        1        |    166     |
|    ycb+potted_meat_can    |   130    |   161    |    49     |       23        |     98     |
|      ycb+power_drill      |    42    |   104    |    17     |       17        |     30     |
|      ycb+pudding_box      |   128    |   172    |    92     |       11        |    106     |
|      ycb+rubiks_cube      |   163    |   175    |    198    |        4        |    130     |
|        ycb+sponge         |   111    |   126    |    182    |       38        |     68     |
|      ycb+strawberry       |   140    |    97    |    144    |        6        |    137     |
|       ycb+sugar_box       |   119    |   170    |    131    |        3        |    100     |
|    ycb+tomato_soup_can    |   104    |   114    |    104    |       21        |     61     |
|     ycb+toy_airplane      |    2     |    21    |     0     |        2        |     1      |
|     ycb+tuna_fish_can     |   157    |   167    |    155    |       12        |     95     |
|      ycb+wood_block       |    93    |   151    |     0     |       11        |     39     |

