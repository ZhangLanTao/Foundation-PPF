import torch
import numpy as np
from torchvision.transforms.functional import to_tensor
from sklearn.decomposition import PCA
from utils import image_util
import matplotlib.pyplot as plt


TORCH_HUB_CACHE_DIR = "/home/zlt/.cache/torch/hub/"


def feature_map_to_rgb(feature_map: np.ndarray):
    # Reshape data for PCA
    flattened_data = feature_map.reshape(-1, feature_map.shape[-1])

    # Perform PCA
    pca = PCA(n_components=3)
    reduced_data = pca.fit_transform(flattened_data)

    # Reshape reduced data for visualization
    reduced_data = reduced_data.reshape(feature_map.shape[0], feature_map.shape[1], 3)

    # Normalize for visualization
    reduced_data -= reduced_data.min()
    reduced_data /= reduced_data.max()

    return reduced_data


class DINO_FeatureExtractor:

    def __init__(self, model_version="dinov2_vitg14_reg", use_layers=[18]):
        '''
        # DINOv2
        dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        dinov2_vitb14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        dinov2_vitl14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
        dinov2_vitg14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')

        # DINOv2 with registers
        dinov2_vits14_reg = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_reg')
        dinov2_vitb14_reg = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
        dinov2_vitl14_reg = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg')
        dinov2_vitg14_reg = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14_reg')
        '''
        self.model_version = model_version
        self.use_layers = use_layers
        self.patch_size = 14
        try:
            self.model = torch.hub.load(
                TORCH_HUB_CACHE_DIR + 'facebookresearch_dinov2_main', self.model_version, source='local'
            )
        except:
            print(f"Loading DINOv2 model {self.model_version} from online repository...")
            self.model = torch.hub.load('facebookresearch/dinov2', self.model_version)
        self.model.cuda().eval()

    def extract_features(self, image):
        x = to_tensor(image).cuda()  # Convert to tensor
        x = x.unsqueeze(0)  # Add batch dimension
        b, c, h, w = x.shape
        assert h % self.model.patch_size == 0 and w % self.model.patch_size == 0

        # Run the model to get features
        with torch.inference_mode():
            # total_layers = len(self.model.blocks)
            out = self.model.get_intermediate_layers(x, self.use_layers, reshape=True, return_class_token=True)
            return out

    def __call__(self, *args, **kwds):
        return self.extract_features(*args, **kwds)


# Example usage
if __name__ == "__main__":
    import json
    import imageio
    import numpy as np
    import matplotlib.pyplot as plt

    def test_DINO(image):
        extractor = DINO_FeatureExtractor(model_version="dinov2_vitg14")

        h, w = image.shape[0:2]
        patches_h, patches_w = h // 14, w // 14
        new_h, new_w = patches_h * 14, patches_w * 14

        image = image[h // 2 - new_h // 2 : h // 2 + new_h // 2, w // 2 - new_w // 2 : w // 2 + new_w // 2]

        # Extract features
        print("DINO feature extractor, input format: ", image.shape)
        out = extractor.extract_features(image)[5]
        patch_token = out[0]
        patch_token = patch_token.squeeze().cpu().numpy().transpose(1, 2, 0)
        print("DINO feature extractor, output format: ", patch_token.shape)

        # Save the PCA visualization
        np.save('output/test_output_DINO.npy', patch_token)  # Save the features
        visualization_image = feature_map_to_rgb(patch_token)
        plt.imsave('output/test_output_DINO.png', visualization_image)

    if False:  # LM dataset
        #################################################################################### LM ########################################################################################
        data_dir = "/mnt/DataDisk1/BOP/lmo/test/000002/"
        camera_info = json.load(open(data_dir + "scene_camera.json"))
        scene_num = 0

        # Load the camera parameters
        camera_K = camera_info["%d" % scene_num]['cam_K']
        camera_K = np.array(camera_K).reshape(3, 3)

        # Load an image
        rgb = imageio.imread(data_dir + "rgb/%06d.png" % scene_num)
        d = imageio.imread(data_dir + "depth/%06d.png" % scene_num)
    #################################################################################### LM end ####################################################################################

    ################################################################################## test mix image ##############################################################################

    if False:  # template data mixed
        data_folder = "/mnt/DataDisk1/BOP_template_224/lm/1/"
        template_rgb = imageio.imread(data_folder + "rgb/template_0150.png")
        template_d = imageio.imread(data_folder + "depth/template_0150.png")
        template_mask = imageio.imread(data_folder + "mask/template_0150.png")
        camera_K = np.array([[1698.5652962498964, 0, 112.0], [0, 1698.5652962498964, 112.0], [0, 0, 1]])

        scene_rgb = imageio.imread("/mnt/DataDisk1/BOP/lm/test/000001/rgb/000000.png")
        scene_d = imageio.imread("/mnt/DataDisk1/BOP/lm/test/000001/depth/000000.png")

        scene_rgb = np.zeros_like(scene_rgb)
        scene_d = np.zeros_like(scene_d)

        rgb = image_util.stamp_image(scene_rgb, template_rgb, template_mask, (0, 0))
        d = image_util.stamp_image(scene_d, template_d, template_mask, (0, 0))

        rgb = image_util.stamp_image(rgb, template_rgb, template_mask, (200, 0))
        d = image_util.stamp_image(d, template_d, template_mask, (200, 0))

        rgb = image_util.stamp_image(rgb, template_rgb, template_mask, (0, 300))
        d = image_util.stamp_image(d, template_d, template_mask, (0, 300))

        rgb = image_util.stamp_image(rgb, template_rgb, template_mask, (200, 200))
        d = image_util.stamp_image(d, template_d, template_mask, (200, 200))

        rgb = image_util.stamp_image(rgb, template_rgb, template_mask, (200, 400))
        d = image_util.stamp_image(d, template_d, template_mask, (200, 400))

        imageio.imwrite("output/mixed.png", rgb)
    ################################################################################## test mix image ###############################################################################

    rgb = imageio.imread("output/rgb000149crop224.png")[:,:, :3]
    test_DINO(rgb)
