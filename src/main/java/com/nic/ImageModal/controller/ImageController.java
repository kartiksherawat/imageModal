package com.nic.ImageModal.controller;

import com.nic.ImageModal.service.ImageClassifierService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

@RestController
@RequestMapping("/api/image")
public class ImageController {

    @Autowired
    private ImageClassifierService classifierService;

    @PostMapping("/predict")
    public ResponseEntity<?> predict(@RequestParam("image") MultipartFile image) {
        if (image.isEmpty() || !image.getContentType().startsWith("image/")) {
            return ResponseEntity.badRequest().body("Invalid image file.");
        }

        try {
            Path tempFile = Files.createTempFile("upload-", ".jpg");
            image.transferTo(tempFile.toFile());

            Map<String, Object> result = classifierService.predict(tempFile);

            Files.deleteIfExists(tempFile); // Clean up temp file
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            return ResponseEntity.status(500).body("Error: " + e.getMessage());
        }
    }
}
