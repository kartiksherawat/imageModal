package com.nic.ImageModal.service;

import ai.djl.modality.Classifications;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.transform.Normalize;
import ai.djl.modality.cv.transform.Resize;
import ai.djl.modality.cv.transform.ToTensor;
import ai.djl.translate.*;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;

import java.util.List;
import java.util.stream.IntStream;

public class ImageTranslator implements Translator<Image, Classifications> {

    private final Pipeline pipeline;

    public ImageTranslator(String ignored) {
        this.pipeline = new Pipeline().add(new Resize(224, 224)).add(new ToTensor()).add(new Normalize(new float[]{0.485f, 0.456f, 0.406f}, new float[]{0.229f, 0.224f, 0.225f}));
    }

    @Override
    public NDList processInput(TranslatorContext ctx, Image input) throws Exception {
        NDManager manager = ctx.getNDManager();
        return pipeline.transform(new NDList(input.toNDArray(manager)));
    }

    @Override
    public Classifications processOutput(TranslatorContext ctx, NDList list) throws Exception {
        int numClasses = (int) list.singletonOrThrow().getShape().get(0);
        List<String> labels = IntStream.range(0, numClasses).mapToObj(i -> "class_" + i).toList(); // Java 16+, or use .collect(Collectors.toList()) for older versions

        return new Classifications(labels, list.singletonOrThrow());
    }

    @Override
    public Batchifier getBatchifier() {
        return Batchifier.STACK;
    }
}
