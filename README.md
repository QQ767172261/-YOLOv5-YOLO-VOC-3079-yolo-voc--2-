![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7c0126ff93b64f178c2e6c365648ed89.png)
停车场空闲车位检测数据集，3079张，提供yolo和voc两种标注方式
2类，标注数量：
car: 71774
free: 62721
image num: 3079![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1027d1713cf04b63a33995a63b160218.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2c476d616c4f419ea0f8486839461441.png)
好的，让我们继续细化如何使用YOLOv5进行停车场空闲车位检测，并处理两种标注方式（YOLO和VOC）。以下是详细的步骤和代码示例。

### 1. 数据集准备

#### 1.1. 数据集结构
确保你的数据集按照以下结构组织：

```
parking_lot_detection/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
├── VOC/
│   ├── Annotations/
│   ├── JPEGImages/
│   ├── ImageSets/
│   │   └── Main/
│   └── SegmentationClass/
│
└── data.yaml
```

#### 1.2. 创建数据配置文件 (`data.yaml`)

```yaml
train: ./parking_lot_detection/images/train
val: ./parking_lot_detection/images/val
test: ./parking_lot_detection/images/test

nc: 2  # 类别数量（2类）
names: ['car', 'free']  # 类别名称

# 下载数据集
download: ''
```

### 2. 数据转换

#### 2.1. VOC 标注转换为 YOLO 标注
YOLOv5 需要的标注格式与 VOC 格式不同。VOC 标注通常包含 XML 文件，而 YOLO 标注是文本文件，每行包含一个边界框的坐标和类别。

```python
import os
import xml.etree.ElementTree as ET

def convert_voc_to_yolo(voc_dir, yolo_dir):
    if not os.path.exists(yolo_dir):
        os.makedirs(yolo_dir)
    
    for xml_file in os.listdir(os.path.join(voc_dir, 'Annotations')):
        if xml_file.endswith('.xml'):
            xml_path = os.path.join(voc_dir, 'Annotations', xml_file)
            img_path = os.path.join(voc_dir, 'JPEGImages', xml_file[:-4] + '.jpg')
            img = cv2.imread(img_path)
            h, w, _ = img.shape
            
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            yolo_file = os.path.join(yolo_dir, xml_file[:-4] + '.txt')
            
            with open(yolo_file, 'w') as f:
                for obj in root.findall('object'):
                    name = obj.find('name').text
                    bbox = obj.find('bndbox')
                    xmin = int(bbox.find('xmin').text)
                    ymin = int(bbox.find('ymin').text)
                    xmax = int(bbox.find('xmax').text)
                    ymax = int(bbox.find('ymax').text)
                    
                    x_center = (xmin + xmax) / (2 * w)
                    y_center = (ymin + ymax) / (2 * h)
                    width = (xmax - xmin) / w
                    height = (ymax - ymin) / h
                    
                    class_id = 0 if name == 'car' else 1
                    
                    f.write(f'{class_id} {x_center} {y_center} {width} {height}\n')

# 示例用法
convert_voc_to_yolo('./parking_lot_detection/VOC', './parking_lot_detection/labels/train')
```

### 3. 安装YOLOv5
确保你已经安装了YOLOv5。

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

### 4. 训练模型

#### 4.1. 配置训练
使用YOLOv5进行停车场空闲车位检测。以下是一个示例命令：

```bash
python train.py --data ./parking_lot_detection/data.yaml --img 640 --batch 16 --epochs 100 --name yolov5_custom_parking_lot_detection --weights yolov5s.pt
```

### 5. 评估模型

#### 5.1. 运行评估
在验证集上评估训练好的模型：

```bash
python val.py --data ./parking_lot_detection/data.yaml --weights runs/train/yolov5_custom_parking_lot_detection/weights/best.pt
```

#### 5.2. 可视化结果
你可以使用`val`命令的`--save`标志来可视化结果：

```bash
python val.py --data ./parking_lot_detection/data.yaml --weights runs/train/yolov5_custom_parking_lot_detection/weights/best.pt --save
```

### 6. 示例代码

#### 6.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./parking_lot_detection/images/train', './parking_lot_detection/images/train_resized')
resize_images('./parking_lot_detection/images/val', './parking_lot_detection/images/val_resized')
resize_images('./parking_lot_detection/images/test', './parking_lot_detection/images/test_resized')
```

### 7. 运行和调试

确保你的环境配置正确，并且所有依赖项都已安装。运行模型训练和评估时，确保模型文件路径正确，并且数据集路径正确。

