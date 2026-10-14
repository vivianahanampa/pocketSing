# --- Standard Library ---
import os
import ast
import time
import random
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, wait

# --- Numerical and Scientific ---
import torch
import numpy as np
import pandas as pd

# --- Visualization ---
import cv2
import imageio
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PIL import Image, ImageDraw, ImageFont

# --- Utilities ---
import tqdm


class drawing:
    def __init__(
        self,
        w=256,
        h=256,
        path_points="",
        radius=1,
        num_cores=8,
        PATH_RESULTS="Results/",
        line_size=6,
        factor=4,
    ):
        """
        Drawing utility for visualizing keypoints and skeletons.

        Args:
            w (int): Width of the canvas.
            h (int): Height of the canvas.
            path_points (str): Path to CSV containing connection data.
            radius (int): Radius for keypoint circles.
            num_cores (int): Number of cores (not currently used).
            PATH_RESULTS (str): Output directory path.
            line_size (int): Line thickness for connections.
            factor (int): Upscaling factor to increase resolution of output image.
        """
        self.num_cores = num_cores
        self.factor = factor
        self.w = w
        self.h = h
        self.path_points = path_points
        self.radius = radius
        self.line_size = line_size
        self.img_base = np.zeros((w, h, 3), np.uint8)

        if self.path_points != "":
            self.connections, self.colors_connections = self.get_connections()

        self.PATH_RESULTS = PATH_RESULTS

    def draw_points(self, keypoints):
        """Draw keypoints as red circles on a blank canvas."""
        img = np.zeros((self.w, self.h, 3), np.uint8)
        for coords in keypoints:
            cor_x = int(coords[0] * self.w)
            cor_y = int(coords[1] * self.h)
            cv2.circle(img, (cor_x, cor_y), self.radius, (0, 0, 255), -1)
        return img

    def put_text(self, img, position=(200, 20), text="", fontsize=16):
        """Overlay text on an image using PIL."""
        pil_img = Image.fromarray(img, "RGB")
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.truetype(
            "Src/datasets/visualization/fonts/arial.ttf", size=fontsize
        )
        color = (0, 255, 0)
        draw.text(position, text, font=font, fill=color)
        return np.array(pil_img)

    def clean2plot(self, keypoints):
        """
        Clean keypoints for visualization only by zeroing out noisy clusters, especially in top-left.
        This prevents visual clutter caused by many keypoints collapsed around (0,0).

        Important: This does not affect training, only visualization.

        Args:
            keypoints (torch.Tensor or np.ndarray): Keypoints tensor.

        Returns:
            torch.Tensor: Cleaned keypoints tensor.
        """
        if isinstance(keypoints, (np.ndarray, np.array)):
            keypoints = torch.from_numpy(keypoints)

        rounded = torch.round(keypoints * 1000) / 1000

        unique_vals1, counts1 = torch.unique(rounded[:, 0], return_counts=True)
        max_count_idx1 = torch.argmax(counts1)
        moda_val1 = unique_vals1[max_count_idx1].item() * 1.05
        moda_count1 = counts1[max_count_idx1].item()

        unique_vals2, counts2 = torch.unique(rounded[:, 1], return_counts=True)
        max_count_idx2 = torch.argmax(counts2)
        moda_val2 = unique_vals2[max_count_idx2].item() * 1.05
        moda_count2 = counts2[max_count_idx2].item()

        average1 = torch.mean(rounded[:, 0])
        average2 = torch.mean(rounded[:, 1])

        if moda_count1 >= 4 and moda_count2 >= 4:
            mask = torch.logical_and(
                rounded[:, 0] <= moda_val1, rounded[:, 1] <= moda_val2
            )
            if moda_val1 < average1 * 0.75 and moda_val2 < average2 * 0.75:
                keypoints[mask] = 0
            elif moda_val1 > average1 * 1.33 and moda_val2 < average2 * 0.75:
                keypoints[mask] = 0

        return keypoints

    def draw_lines(
        self,
        keypoints,
        text_left="",
        text_right="",
        keypoint_attention_map=None,
        flag_clean=True,
        fontsize=None,
        factor=None,
    ):

        factor = factor if factor is not None else self.factor

        """
        Draws a skeleton with connected keypoints and optional attention weights. Includes optional
        overlay of two text labels and scaling for high-resolution visualization.

        Args:
            keypoints (np.ndarray or torch.Tensor): Keypoints array of shape (N, 2) with normalized coordinates in [0, 1].
            text_left (str): Optional text to overlay on the left side.
            text_right (str): Optional text to overlay on the right side.
            keypoint_attention_map (torch.Tensor, optional): Attention weights per keypoint. If provided,
                it should be a tensor of shape (1, 1, 2*num_keypoints) and will be used to scale radius.
            flag_clean (bool): Whether to apply `clean2plot` to remove outlier clusters for cleaner display.
            factor (int): Upscaling factor to increase resolution of output image.
            fontsize (int, optional): Font size for overlayed text. Defaults to 16 * factor.

        Returns:
            np.ndarray: Rendered image with skeleton and optional attention circles.
        """
        if flag_clean:
            keypoints = self.clean2plot(keypoints)

        # Normalize attention map to [1, self.radius+1] if provided
        if keypoint_attention_map is not None and torch.is_tensor(
            keypoint_attention_map
        ):
            num_kpts = keypoint_attention_map.shape[2] // 2
            keypoint_attention_map = (
                keypoint_attention_map.view(num_kpts, 2).cpu().numpy()
            )

            min_val = keypoint_attention_map.min()
            max_val = keypoint_attention_map.max()
            range_val = max(max_val - min_val, 1e-8)  # Avoid division by zero

            # Normalize and scale
            keypoint_attention_map = (keypoint_attention_map - min_val) / range_val
            keypoint_attention_map = keypoint_attention_map * self.radius + 1

        # Initialize black canvas
        img = np.zeros((self.w * factor, self.h * factor, 3), np.uint8)

        # Prepare font size
        if fontsize is None:
            fontsize = 16 * factor

        # Draw optional text overlays
        if text_right:
            img = self.put_text(
                img, (200 * factor, 20), text=text_right, fontsize=fontsize
            )
        if text_left:
            img = self.put_text(img, (20, 20), text=text_left, fontsize=fontsize)

        # Draw lines between connected keypoints
        num_keypoints = len(keypoints)
        for idx, (start_idx, end_idx) in enumerate(self.connections):
            if start_idx < num_keypoints and end_idx < num_keypoints:
                x1, y1 = keypoints[start_idx]
                x2, y2 = keypoints[end_idx]

                if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                    pt1 = (int(x1 * self.w * factor), int(y1 * self.h * factor))
                    pt2 = (int(x2 * self.w * factor), int(y2 * self.h * factor))

                    if pt1[0] >= 10 and pt1[1] >= 10 and pt2[0] >= 10 and pt2[1] >= 10:
                        cv2.line(
                            img, pt1, pt2, self.colors_connections[idx], self.line_size
                        )

        # Draw each keypoint as a circle (with optional attention radius)
        for idx, (x, y) in enumerate(keypoints):
            center = (int(x * self.w * factor), int(y * self.h * factor))

            if keypoint_attention_map is not None:
                radius = max(
                    int(
                        (
                            keypoint_attention_map[idx][0]
                            + keypoint_attention_map[idx][1]
                        )
                        / 2
                    ),
                    1,
                )
            else:
                radius = self.radius

            cv2.circle(img, center, radius, (255, 255, 255), -1)

            # Optional: label with index number
            img = self.put_text(
                img, center, text=str(idx + 1), fontsize=int(1.5 * factor)
            )

        return img

    def get_connections(self):
        """
        Load and parse the joint connections between keypoints from a CSV file.
        Each connection includes a start (origin), end (target), and optional color.

        Returns:
            connections (np.ndarray): Array of shape (N, 2) with joint index pairs.
            colors_connections (list): List of RGB color tuples for each connection.
        """
        points_joints_info = pd.read_csv(self.path_points).dropna(
            subset=["origin", "target"]
        )
        ori = (points_joints_info.origin - 1).astype(int).values
        tar = (points_joints_info.target - 1).astype(int).values
        connections = np.stack([ori, tar], axis=1)
        colors_connections = (
            points_joints_info["color"].apply(ast.literal_eval).tolist()
        )
        return connections, colors_connections

    def save_video(
        self, list_images, suffix="train", folder="Results/images/keypoints/"
    ):
        """
        Save a sequence of images into an MP4 video using OpenCV.

        Args:
            list_images (list): List of RGB images (np.ndarray).
            suffix (str): Suffix for filename.
            folder (str): Output folder path.

        Returns:
            str: Path to saved video.
        """
        height, width, _ = list_images[0].shape
        video_output = f"{folder}matrix_25_gloss_{suffix}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_output, fourcc, 1, (width, height))

        for image in list_images:
            video_writer.write(cv2.cvtColor(image.astype("uint8"), cv2.COLOR_RGB2BGR))

        video_writer.release()
        print("Video saved:", video_output)
        return video_output

    def get_image_frame(
        self,
        id_frame,
        list_keypoints_instance,
        list_label_name,
        suffix,
        folder="",
        pbar=None,
        keypoint_attention_map=None,
        size_keypoints=None,
        cleanup=True,
    ):
        """
        Draws a 5x5 grid of sign skeletons for a specific frame index (id_frame).

        Args:
            id_frame (int): Index of the frame to draw.
            list_keypoints_instance (list): List of np.ndarray keypoints [T, K, 2] per sample.
            list_label_name (list): List of gloss names corresponding to each sample.
            suffix (str): Suffix for the saved image.
            pbar (tqdm or None): Optional progress bar to update.
            keypoint_attention_map (torch.Tensor or None): Optional per-keypoint attention map.
            size_keypoints (int or None): Optional number of keypoints to draw (e.g., 54, 96).
            folder (str): Output folder. If empty, uses default path.
            cleanup (bool): Whether to delete the temporary image file after reading.

        Returns:
            np.ndarray: RGB image (H x W x 3).
        """
        fig, axs = plt.subplots(5, 5, figsize=(20, 20))
        num_samples = min(25, len(list_keypoints_instance))

        for i in range(5):
            for j in range(5):
                idx = i * 5 + j
                if idx >= num_samples:
                    axs[i, j].axis("off")
                    continue

                keypoints_instance = list_keypoints_instance[idx]
                label_name = list_label_name[idx]

                frame_index = (
                    id_frame
                    if id_frame < keypoints_instance.shape[0]
                    else keypoints_instance.shape[0] - 1
                )
                frame_suffix = (
                    str(id_frame)
                    if id_frame < keypoints_instance.shape[0]
                    else f"{frame_index}_last"
                )

                # Select keypoints and offset for visualization
                kp_frame = keypoints_instance[frame_index]
                if size_keypoints is not None:
                    kp_frame = kp_frame[:size_keypoints, :]
                img = self.draw_lines(
                    kp_frame + 0.5,
                    text_left=label_name,
                    text_right=frame_suffix,
                    keypoint_attention_map=keypoint_attention_map,
                )

                axs[i, j].imshow(img)
                axs[i, j].axis("off")

        fig.tight_layout()

        # Output path
        random_tag = f"{random.randrange(20000)}_{random.randrange(20000)}"
        folder_save = folder if folder else f"{self.PATH_RESULTS}images/keypoints/"
        os.makedirs(folder_save, exist_ok=True)
        save_path = f"{folder_save}matrix_25_gloss_{suffix}_{id_frame}_{random_tag}.jpg"

        fig.savefig(save_path)
        plt.close(fig)

        img = plt.imread(save_path)
        time.sleep(0.001)

        if cleanup:
            try:
                os.remove(save_path)
            except BaseException:
                pass

        if pbar is not None:
            pbar.update(1)

        return img

    def get_video_frames_25_glosses_batch(
        self,
        list_keypoints_instance_original,
        list_label_name_original,
        suffix="train",
        keypoint_attention_map=None,
        save_gif=True,
        folder="",
    ):
        """
        Generate and optionally save a sequence of images showing 25 glosses across multiple video frames.

        Args:
            list_keypoints_instance_original (list): A list of torch tensors containing the keypoints for each gloss instance.
            list_label_name_original (list): A list of strings corresponding to the label names for each gloss instance.
            suffix (str): A string to append to the saved file name.
            keypoint_attention_map (torch.Tensor or None): Optional attention map per keypoint.
            save_gif (bool): Whether to save the sequence as a .gif file.
            folder (str): Custom folder path to save output. If empty, default PATH_RESULTS is used.

        Returns:
            list: A list of rendered frame images.
            str: Path to the saved gif file (if saved).
        """
        list_keypoints_instance = []
        list_label_name = []
        max_frames = 0

        # Convert and store keypoints and labels
        for keypoints_instance, video_name in zip(
            list_keypoints_instance_original, list_label_name_original
        ):
            keypoints_instance = np.array(
                keypoints_instance.view(
                    keypoints_instance.shape[0], keypoints_instance.shape[1] // 2, 2
                ).cpu()
            )
            label_name = video_name.split("/")[-1]  # Extract filename as label
            max_frames = max(max_frames, keypoints_instance.shape[0])
            list_keypoints_instance.append(keypoints_instance)
            list_label_name.append(label_name)

        list_images = []

        # Draw all frames using multithreading
        with tqdm.tqdm(
            range(max_frames),
            total=max_frames,
            desc="Drawing:",
            bar_format="{desc:<18.23}{percentage:3.0f}%|{bar:20}{r_bar}",
        ) as pbar:
            with ThreadPoolExecutor(max_workers=self.num_cores) as ex:
                futures = [
                    ex.submit(
                        self.get_image_frame,
                        id_frame,
                        list_keypoints_instance,
                        list_label_name,
                        suffix,
                        folder=folder,
                        pbar=pbar,
                        keypoint_attention_map=keypoint_attention_map,
                    )
                    for id_frame in range(max_frames)
                ]

            wait(futures)
            list_images = [future.result() for future in futures]

        folder_save = folder if folder else f"{self.PATH_RESULTS}images/keypoints/"

        # Save as .gif if required
        if save_gif:
            print("Saving", f"{folder_save}matrix_25_gloss_{suffix}.gif")
            imageio.mimsave(
                f"{folder_save}matrix_25_gloss_{suffix}.gif", list_images, fps=1
            )

        return list_images, f"{folder_save}matrix_25_gloss_{suffix}.gif"

    def show_gif(self, list_images, figsize=(15, 15), interval=400, repeat_delay=1000):
        """
        Displays a sequence of images as an animated GIF inside a Jupyter Notebook.

        Args:
            list_images (List[np.ndarray]): List of RGB images to animate.
            figsize (Tuple[int, int]): Size of the matplotlib figure.
            interval (int): Time between frames in milliseconds.
            repeat_delay (int): Delay before repeating the animation (in ms).

        Returns:
            IPython.display.HTML: HTML object containing the embedded animation.
        """
        from IPython.display import HTML

        fig, ax = plt.subplots(figsize=figsize)
        ax.axis("off")

        ims = [[ax.imshow(img, animated=True)] for img in list_images]

        ani = animation.ArtistAnimation(
            fig, ims, interval=interval, blit=True, repeat_delay=repeat_delay
        )

        plt.close(fig)  # Prevent duplicate output in Jupyter
        return HTML(ani.to_jshtml())

    def plot_image_matrix(
        self,
        list_imgs,
        titles=[],
        factor=1,
        factor_2=8,
        save=False,
        save_path="plot.png",
        show=True,
        title="",
    ) -> np.ndarray:
        """
        Muestra una matriz 3xN de imágenes, permite guardar, mostrar y retornar como array.

        Args:
            list_imgs: lista de listas de imágenes (por fila)
            titles: títulos para cada fila
            factor, factor_2: escalado del tamaño de figura
            save (bool): si es True, guarda la figura
            save_path (str): ruta para guardar la figura
            show (bool): si es True, muestra la figura con plt.show()

        Returns:
            img_array: imagen renderizada como numpy array (H, W, 3)
        """
        n_rows = len(list_imgs)

        if n_rows > 1:
            n_cols = max(len(list_imgs[0]), len(list_imgs[1]))
        else:
            n_cols = len(list_imgs[0])

        print((int(n_cols * factor), int(n_rows * factor_2)))
        fig, axs = plt.subplots(
            n_rows, n_cols, figsize=(int(n_cols * factor), int(n_rows * factor_2))
        )

        for row_idx, img_list in enumerate(list_imgs):
            for col_idx, img in enumerate(img_list):
                if n_rows == 1:
                    ax = axs[col_idx]
                elif n_cols == 1:
                    ax = axs[row_idx]
                else:
                    ax = axs[row_idx, col_idx]
                ax.imshow(img)
                ax.axis("off")
                if col_idx == 0 and row_idx < len(titles):
                    ax.set_title(
                        titles[row_idx], loc="center", fontsize=12
                    )  # , loc='left'

            # Hide any unused bottom subplots (3 empty ones)
            for col_idx in range(0, int(n_cols)):
                axs[row_idx, col_idx].axis("off")

        plt.suptitle(title)
        plt.tight_layout()

        # Guardar si se pide
        if save:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Imagen guardada en: {save_path}")

        # Convertir la figura a numpy array
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        img_pil = Image.open(buf).convert("RGB")
        img_array = np.array(img_pil)
        buf.close()

        if show:
            plt.show()
        else:
            plt.close(fig)

        return img_array
