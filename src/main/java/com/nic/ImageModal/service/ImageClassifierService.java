package com.nic.ImageModal.service;

import ai.djl.inference.Predictor;
import ai.djl.modality.Classifications;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.training.util.ProgressBar;
import ai.djl.translate.Translator;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;

import java.nio.file.Path;
import java.util.*;

@Service
public class ImageClassifierService {

    private final Criteria<Image, Classifications> criteria;

//    private final ZooModel<Image, Classifications> model;
//    private final Predictor<Image, Classifications> predictor;

    public ImageClassifierService() throws Exception {
        try {
            Path modelPath = new ClassPathResource("static/MGNREGAMODEL_efficientnet_v2.pt").getFile().toPath();
            Translator<Image, Classifications> translator = new ImageTranslator(""); // ignored param

            this.criteria = Criteria.builder().setTypes(Image.class, Classifications.class).optModelPath(Path.of(modelPath.toString())).optTranslator(translator).optEngine("PyTorch").optProgress(new ProgressBar()).build();
        } catch (Exception e) {
            e.printStackTrace();
            throw e;
        }
    }

    private static final List<String> CUSTOM_LABELS = Arrays.asList("building", "bunds", "canals", "livestock shelter", "plantation", "ponds", "roads", "soak pit");

    public Map<String, Object> predict(Path imagePath) throws Exception {
        try (ZooModel<Image, Classifications> model = criteria.loadModel(); Predictor<Image, Classifications> predictor = model.newPredictor()) {

            Image img = ImageFactory.getInstance().fromFile(imagePath);
            Classifications predictions = predictor.predict(img);

            Map<String, Object> response = new HashMap<>();
            String predictedClass = predictions.best().getClassName();

            int index = Integer.parseInt(predictedClass.replace("class_", ""));
            response.put("predicted", CUSTOM_LABELS.get(index));

            Map<String, Float> scores = new HashMap<>();
            for (Classifications.Classification item : predictions.items()) {
                int idx = Integer.parseInt(item.getClassName().replace("class_", ""));
                scores.put(CUSTOM_LABELS.get(idx), (float) item.getProbability());
            }

            response.put("confidenceScores", scores);

            return response;
        }
    }

}

