import cv2
import csv
import os
import glob
import numpy as np
from torch.utils import data as data

from basicsr.data.transforms import augment
from basicsr.utils import img2tensor


class transparant_image_dataset(data.Dataset):
    """
    Paired image dataset for image restoration.
    Args:
        input_dir : dir of input file(IR(480x640x2) & phase(480x640x2))
        rgb_dir : dir of rgb image
        rgb_gt_dir : dir of rgb ground truth image
        gt_dir : dir of ground truth(phase(480x640))
    """

    def __init__(self, opt):
        super(transparant_image_dataset, self).__init__()

        self.opt = opt
        self.datasets = opt['dataset']

        self.paths = []
        for index, dataset in self.datasets.items():
            times = dataset['times']
            if times < 1.0:
                _list = self._create_lists_filenames(dataset['dataroot_lq'],
                                                    dataset['dataroot_gt'],
                                                    dataset['categories'],
                                                    index)
                num = int(len(_list) * times)
                self.paths += _list[:num]
            else:
                for i in range(times):
                    self.paths += self._create_lists_filenames(dataset['dataroot_lq'],
                                                                dataset['dataroot_gt'],
                                                                dataset['categories'],
                                                                index)

        self.transfer_matrix = [[1.07563474e+00, 3.50778906e-02, 9.90288615e-19],
                                [-4.09441859e-02, 1.08756152e+00, -9.40110225e-19],
                                [3.51536186e-01, -1.77158746e+00, 1.00000000e+00],
                                [-3.94363971e+01, 1.95695447e+01, 5.29526487e-16]]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        '''
        Returns an item from the dataset at the given index. 

        Args:
            index (int): index of the item required from dataset.

        Returns:
            _ir_tensor : Tensor of ir image
            _phase_tensor : Tensor of phase image
            _mask_tensor: Tensor of mask where transparent object exist
            _gt_img_tensor : Tensor of gt image
        '''

        scale = self.opt['scale']
        index = index % len(self.paths)

        ir_path_50M = self.paths[index]["input_ir_path_50M"]
        ir_path_25M = self.paths[index]['input_ir_path_25M']
        phase_path_50M = self.paths[index]['input_phase_path_50M']
        phase_path_25M = self.paths[index]['input_phase_path_25M']
        gt_path = self.paths[index]['gt_path']
        gt_mask_path = self.paths[index]['gt_mask']


        # load input data and ground truth by index
        _ir_50M = self._read_csv(ir_path_50M)
        _ir_25M = self._read_csv(ir_path_25M)
        _phase_50M = self._read_csv(phase_path_50M)
        _phase_50M[_phase_50M > 1.5] = 1.5
        _phase_25M = self._read_csv(phase_path_25M)
        _phase_25M[_phase_25M > 1.5] = 1.5
        _gt_img = self._read_csv(gt_path)
        _gt_img[_gt_img > 1.5] = 1.5
        _gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)

        _input = np.dstack((_phase_50M, _ir_50M, _phase_25M, _ir_25M))
        _gt_img = np.expand_dims(_gt_img, axis=2)
        _gt_mask = np.expand_dims(_gt_mask, axis=2)

        # Apply image augmentations and convert to Tensor
        _input, _gt_img, _gt_mask = augment(
            [_input, _gt_img, _gt_mask], self.opt['use_flip'], self.opt['use_rot'])

        # print("show image")
        # cv2.imwrite('../gt.png', _gt_img * 255.0 /4096.0)
        # cv2.imwrite('../lq.png', _input[:,:,0] * 255.0 /4096.0)
        # cv2.imwrite('../gt_mask.png', _gt_mask * 255.0)

        _input, _gt_img, _gt_mask = img2tensor(
            [_input, _gt_img, _gt_mask], bgr2rgb=False, float32=True)

        return {
            'lq': _input,
            'gt': _gt_img,
            'gt_mask': _gt_mask
        }
        # return _input, _gt_img, _gt_mask

    def _generate_mask(self, rgb_path, rgb_gt_path, zmap, object_amount):
        rgb = cv2.imread(rgb_path)
        rgb_gt = cv2.imread(rgb_gt_path)

        if rgb.shape != (480, 640, 3):
            cv2.flip(rgb, 0, rgb)
            rgb = rgb.transpose(1, 0, 2)
        if rgb_gt.shape != (480, 640, 3):
            cv2.flip(rgb_gt, 0, rgb_gt)
            rgb_gt = rgb_gt.transpose(1, 0, 2)

        mask = np.zeros(rgb.shape, dtype=np.uint8)
        mask = cv2.absdiff(rgb, rgb_gt)
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)

        zmap = zmap * 1.5 /4096.0

        for i in range(rgb.shape[0]):
            for j in range(rgb.shape[1]):
                if mask[i][j] > 30:
                    mask[i][j] = 255
                else:
                    mask[i][j] = 0
        ret, thresh = cv2.threshold(mask, 10, 255, 0)
        contours, hierarchy = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if len(contours) == 0:
            raise ValueError('Cannot mask for find transparent object')

        areas = sorted(contours, key=cv2.contourArea, reverse=True)
        rgb_mask = np.zeros(mask.shape, dtype=np.float32)
        ir_mask = np.zeros(mask.shape, dtype=np.float32)

        for i in range(object_amount):
            area = areas[i]
    
            x, y, w, h = cv2.boundingRect(area)
            x1, x2 = int(x - 0.5 * w), int(x + 1.5 * w)
            y1, y2 = int(y - 0.5 * h), int(y + 1.5 * h)

            y1 = y1 if y1 > 0 else 0
            x1 = x1 if x1 > 0 else 0
            y2 = y2 if y2 < 480 else 479
            x2 = x2 if x2 < 640 else 639
            
            rgb_mask[y1:y2, x1:x2] = 1

            if rgb_mask[y1:y2, x1:x2].shape[0] < 10 or rgb_mask[y1:y2, x1:x2].shape[1] < 10:
                return False, ir_mask
            # rgb rotate to ir
            mat = np.zeros([4, 4])
            mat[0, 0] = x1
            mat[0, 1] = y1
            mat[0, 2] = zmap[int(mat[0, 1]), int(mat[0, 0])]
            mat[0, 3] = 1
            mat = np.zeros([4, 4])
            mat[1, 0] = x2
            mat[1, 1] = y2
            mat[1, 2] = zmap[int(mat[1, 1]), int(mat[1, 0])]
            mat[1, 3] = 1
            mat_ = np.dot(mat, self.transfer_matrix)
            x1_, x2_, y1_, y2_ = mat_[0, 0], mat_[1, 0], mat_[0, 1], mat_[1, 1]
            x1_, x2_, y1_, y2_ = int(x1_), int(x2_), int(y1_), int(y2_)

            crop = rgb_mask[y1:y2, x1:x2]
            w_, h_ = x2_ - x1_, y2_ - y1_
            if y2_ - y1_ > 480:
                h_ = 480
            if x2_ - x1_ > 640:
                w_ = 640
            crop = cv2.resize(crop, (w_, h_))
            
            ir_mask[y1_:y2_, x1_:x2_] = crop

        ir_mask = np.expand_dims(ir_mask, axis=2)

        return True, ir_mask

    def _sort_file(self, x):
        tmp = ''.join(xi for xi in x if xi.isdigit())
        return int(tmp)

    def _read_csv(self, n, rows=480, cols=640):
        with open(n, newline='', encoding="utf-8") as f:
            data = list(csv.reader(f))
        x = np.array(data)
        dataArr = np.array(data)
        dataArr = dataArr[:, 0:640]
        dataArr = dataArr.astype(np.float32)
        zmap = dataArr.reshape([rows, cols])

        return zmap

    def _create_lists_filenames(self, images_dir, gt_dir, _categories, object_amount):
        """
        Creates a list of filenames of images, ground truth and mask

        Args:
            images_dir (str): Path to the dir where images are stored
            gt_dir (str): Path to the dir where ground truth are stored

        Raises:
            ValueError: If the given directories are invalid
            ValueError: No images were found in given directory
            ValueError: Number of images and ground truth do not match
        """
        assert os.path.isdir(
            images_dir), 'Dataloader given images directory that does not exist: "%s"' % (images_dir)
        assert os.path.isdir(
            gt_dir), 'Dataloader given images directory that does not exist: "%s"' % (gt_dir)

        # Create list of filenames
        _datalist_input_ir = {"50M": [], "25M": []}
        _datalist_input_phase = {"50M": [], "25M": []}
        # _rgb = []
        # _gt_rgb = []
        _gt_mask = []
        _gt = []

        for category in _categories:
            for freq in ["50M", "25M"]:
                for kind in ["confidence", "phase"]:
                    image_search_str = images_dir + '/' + category + '/data/' + freq + '/' + kind + '//'
                    if kind == "confidence":
                        image_search_str = image_search_str + "/*.csv" 
                        imagepaths = sorted(
                            glob.glob(image_search_str), key=self._sort_file)
                        _datalist_input_ir[freq] = _datalist_input_ir[freq] + imagepaths
                    elif kind == "phase":
                        image_search_str = image_search_str + "/*.csv"
                        imagepaths = sorted(
                            glob.glob(image_search_str), key=self._sort_file)
                        _datalist_input_phase[freq] = _datalist_input_phase[freq] + imagepaths

        num_images = len(_datalist_input_ir["50M"])
        if num_images == 0:
            raise ValueError(
                'No images found in given directory. Searched in dir: {} '.format(images_dir))

        if gt_dir:
            for category in _categories:
                image_search_str = gt_dir + '/' +  category + "/gt/100M/phase/*.csv"
                imagepaths = sorted(
                    glob.glob(image_search_str), key=self._sort_file)
                _gt = _gt + imagepaths
            num_gt = len(_gt)
            if num_gt == 0:
                raise ValueError(
                    'No labels found in given directory. Searched for {}'.format(image_search_str))
            if num_images != num_gt:
                raise ValueError('The number of images and ground truth do not match. Please check data,' +
                                 'found {} images and {} gt in dirs:\n'.format(num_images, num_gt) +
                                 'images: {}\ngt: {}\n'.format(images_dir, gt_dir))

        # if rgb_dir:
        #     #generate RGB dir list
        #     for category in _categories:
        #         image_search_str = rgb_dir + '/' + category + "/rgb/*.png"
        #         imagepaths = sorted(
        #             glob.glob(image_search_str), key=self._sort_file)
        #         _rgb = _rgb + imagepaths

        #     num_rgb_images = len(_rgb)
        #     if num_rgb_images == 0:
        #         raise ValueError(
        #             'No images found in given directory. Searched in dir: {} '.format(rgb_dir))
        #     #generate ground truth RGB dir list
        #     for category in _categories:
        #         image_search_str = rgb_gt_dir + '/' + category + "/rgb_gt/*.png"
        #         imagepaths = sorted(
        #             glob.glob(image_search_str), key=self._sort_file)
        #         _gt_rgb = _gt_rgb + imagepaths

        #     num_rgb_gt = len(_gt_rgb)
        #     if num_rgb_gt == 0:
        #         raise ValueError(
        #             'No labels found in given directory. Searched for {}'.format(image_search_str))
        #     if num_rgb_images != num_rgb_gt:
        #         raise ValueError('The number of images and ground truth do not match. Please check data,' +
        #                          'found {} images and {} gt in dirs:\n'.format(num_rgb_images, num_rgb_gt) +
        #                          'images: {}\ngt: {}\n'.format(rgb_dir, rgb_gt_dir))

        for category in _categories:
            image_search_str = gt_dir + '/' +  category + "/mask/*.png"
            imagepaths = sorted(
                glob.glob(image_search_str), key=self._sort_file)
            _gt_mask = _gt_mask + imagepaths
        num_gt_mask = len(_gt_mask)
        if num_gt_mask == 0:
            raise ValueError(
                'No mask found in given directory. Searched for {}'.format(image_search_str))
        if num_images != num_gt_mask:
            raise ValueError('The number of images and ground truth do not match. Please check data,' +
                                'found {} images and {} gt in dirs:\n'.format(num_images, num_gt_mask) +
                                'images: {}\ngt: {}\n'.format(images_dir, gt_dir))


        amount = ''.join(xi for xi in object_amount if xi.isdigit())
        paths = []
        for idx in range(num_gt_mask):
            paths.append(dict([('input_ir_path_50M', _datalist_input_ir["50M"][idx]),
                            ('input_ir_path_25M', _datalist_input_ir["25M"][idx]),
                            ('input_phase_path_50M', _datalist_input_phase["50M"][idx]),
                            ('input_phase_path_25M', _datalist_input_phase["25M"][idx]),
                            ('gt_mask', _gt_mask[idx]),
                            ('gt_path', _gt[idx]), 
                            ('object_amount', int(amount))]))
        return paths
