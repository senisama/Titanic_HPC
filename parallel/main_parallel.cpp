#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <omp.h>

// Structure pour stocker un passager
struct Passenger {
    int id;
    int survived;
    int pclass;
    std::string sex;
    int sex_num;
    float age;
};

// Fonction de distance (IA)
float calculateDistance(const Passenger& p1, const Passenger& p2) {
    return std::sqrt(std::pow(p1.pclass - p2.pclass, 2) +
                     std::pow(p1.sex_num - p2.sex_num, 2) +
                     std::pow(p1.age - p2.age, 2));
}

int main() {
    std::ifstream file("../data/train.csv");
    if (!file.is_open()) {
        std::cerr << "Erreur : Impossible d'ouvrir le fichier !" << std::endl;
        return 1;
    }

    std::string line;
    std::getline(file, line); // Sauter Header
    std::vector<Passenger> passengers;

    // ========== ETAPE 1 : PARSING ET CHARGEMENT DES DONNEES ==========
    // Sequentiel par nature (lecture fichier = I/O sequentielle)
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string temp;
        Passenger p;

        try {
            std::getline(ss, temp, ',');
            if (temp.empty()) continue;
            p.id = std::stoi(temp);

            std::getline(ss, temp, ',');
            p.survived = std::stoi(temp);

            std::getline(ss, temp, ',');
            p.pclass = std::stoi(temp);

            if (ss.peek() == '"') {
                ss.ignore();
                std::getline(ss, temp, '"');
                std::getline(ss, temp, ',');
            } else {
                std::getline(ss, temp, ',');
            }

            std::getline(ss, p.sex, ',');
            p.sex_num = (p.sex == "female") ? 1 : 0;

            std::getline(ss, temp, ',');
            if (!temp.empty()) {
                p.age = std::stof(temp);
            } else {
                p.age = -1.0f;
            }

            passengers.push_back(p);
        } catch (...) {
            continue;
        }
    }

    int n = (int)passengers.size();
    std::cout << "Chargement termine. Total passagers : " << n << std::endl;

    // ========== ETAPE 2 : IMPUTATION DES VALEURS MANQUANTES (PARALLELE) ==========
    // Calcul parallele de la somme et du compte des ages valides
    float sumAge = 0.0f;
    int countValidAge = 0;

    #pragma omp parallel for reduction(+:sumAge, countValidAge)
    for (int i = 0; i < n; i++) {
        if (passengers[i].age != -1.0f) {
            sumAge += passengers[i].age;
            countValidAge++;
        }
    }

    float meanAge = sumAge / countValidAge;

    // Remplacement parallele des ages manquants par la moyenne
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        if (passengers[i].age == -1.0f) {
            passengers[i].age = meanAge;
        }
    }

    std::cout << "Moyenne d'age calculee et appliquee : " << meanAge << std::endl;

    // ========== ETAPE 3 : NORMALISATION MIN-MAX (PARALLELE) ==========
    // Recherche parallele du min et max
    float minAge = 1000.0f, maxAge = 0.0f;

    #pragma omp parallel for reduction(min:minAge) reduction(max:maxAge)
    for (int i = 0; i < n; i++) {
        if (passengers[i].age < minAge) minAge = passengers[i].age;
        if (passengers[i].age > maxAge) maxAge = passengers[i].age;
    }

    // Application parallele de la normalisation
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        passengers[i].age = (passengers[i].age - minAge) / (maxAge - minAge);
    }

    std::cout << "Normalisation Min-Max appliquee (age entre 0 et 1)" << std::endl;

    // ========== ETAPE 4 : PREDICTION KNN PARALLELE (K=3) ==========
    std::cout << "Lancement des predictions KNN paralleles (K=3)..." << std::endl;

    int K = 3;
    int correct_predictions = 0;

    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic) reduction(+:correct_predictions)
    for (int i = 0; i < n; i++) {
        std::vector<std::pair<float, int>> distances;
        distances.reserve(n - 1);

        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            float dist = calculateDistance(passengers[i], passengers[j]);
            distances.push_back({dist, passengers[j].survived});
        }

        std::partial_sort(distances.begin(), distances.begin() + K, distances.end());

        int votes = 0;
        for (int k = 0; k < K; k++) {
            votes += distances[k].second;
        }
        int prediction = (votes > K / 2) ? 1 : 0;

        if (prediction == passengers[i].survived) {
            correct_predictions++;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;

    // --- RESULTATS ---
    float accuracy = (float)correct_predictions / n * 100;
    std::cout << "Precision de l'IA    : " << accuracy << "%" << std::endl;
    std::cout << "Temps de calcul (Parallel - " << omp_get_max_threads()
              << " threads) : " << duration.count() << " secondes" << std::endl;

    return 0;
}
