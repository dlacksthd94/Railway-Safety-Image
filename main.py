import os
from modules import (
    build_config,
    fetch_image_cand, fetch_image_seq, pano_to_subviews,
    run_COLMAP, visualize_COLMAP, train_gs, visualize_gs,
)
from modules.augment_image import FeatureManipulator

print('###########################################################################')
print('###########################################################################')


############### config
cfg = build_config()
print('------------Configuration DONE!!------------')


############### scrape crossing images from mapillary (ONLY ONE-TIME TASK FOR EVALUATION)
# df_image_cand = fetch_image_cand(cfg)
df_image_seq = fetch_image_seq(cfg, download=True)
# df_image_panomap = pano_to_subviews(cfg)
print('------------Scraping Images DONE!!------------')


############### manipulate images
# model_name = 'flux3'
# model_name = 'qwen_edit'
# model_name = 'qwen2'
# model_name = 'openai'
# model_name = 'gemini'
# instruction = "Remove the median and draw double yellow center lines as the shape of the original median."
# instruction = "Remove the median and draw yellow center lines on the edge of the original median."
# instruction = "Replace the median with yellow center lines."
# manipulator = FeatureManipulator(cfg=cfg, model_name=model_name, instruction=instruction)
# for _ in range(2):
#     manipulator.run()

############### 3D reconstruction
target_seq_id = 'Sw3JZqKE9vmVxRfA0OPbnr'
# run_COLMAP(cfg, target_seq_id)
# visualize_COLMAP(cfg, target_seq_id)
# train_gs(cfg, target_seq_id)
# visualize_gs(cfg, target_seq_id)

print('###########################################################################')
print('###########################################################################')
