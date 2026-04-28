#include <iostream> 
#include <fstream> //manipuler des fichiers
#include <vector> //manipuler tabs intelligents 
#include <string> 
#include <sstream> //outil pour decouper ligne en morceaux
#include <cmath> //calcul de racine carrée
#include <algorithm> //pour trier les distances
#include <chrono>//pour mesurer le temps d'execution

// Structure pour stocker un passager
struct Passenger {
    int id;
    int survived;
    int pclass;
    std::string sex;
    int sex_num;
    float age;
    
};

// 1. Fonction de distance 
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
    // Lecture du fichier CSV et extraction des colonnes pertinentes
    // Conversion des données textuelles en types numériques
    // Gestion des guillemets dans les noms et des valeurs manquantes

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string temp;
        Passenger p;

        try {
            // 1. ID
            std::getline(ss, temp, ',');
            if(temp.empty()) continue; 
            p.id = std::stoi(temp);

            // 2. Survived
            std::getline(ss, temp, ',');
            p.survived = std::stoi(temp);

            // 3. Pclass
            std::getline(ss, temp, ',');
            p.pclass = std::stoi(temp);

            // 4. Name (Le piège : on gère les guillemets)
            if (ss.peek() == '"') { // Si la colonne commence par un guillemet
                ss.ignore(); // On ignore le premier "
                std::getline(ss, temp, '"'); // On lit tout jusqu'au deuxième "
                std::getline(ss, temp, ','); // On consomme la virgule qui suit
            } else {
                std::getline(ss, temp, ','); // Cas normal sans guillemets
            }

            // 5. Sex
            std::getline(ss, p.sex, ',');
            p.sex_num = (p.sex == "female") ? 1 : 0;

            // 6. Age
            std::getline(ss, temp, ',');
            if(!temp.empty()) {
                p.age = std::stof(temp);
            } else {
                p.age = -1.0; 
            }

            passengers.push_back(p);
        } catch (...) {
            // Pour éviter que le programme crash si une ligne est mal formée
            continue; 
        }
    }

    std::cout << "Chargement terminé. Total passagers : " << passengers.size() << std::endl;
    
    // ========== ETAPE 3 : IMPUTATION DES VALEURS MANQUANTES ==========
    // Calcul de la moyenne des âges valides et remplacement des -1.0 par cette moyenne
    float sumAge = 0;
    int countValidAge = 0;

    // Calculer la moyenne des âges (en excluant les -1.0)
for (const auto& p : passengers) {
    if (p.age != -1.0) {
        sumAge += p.age;
        countValidAge++;
    }
}
float meanAge = sumAge / countValidAge;

    // Remplacer les âges manquants (-1.0) par la moyenne calculée
for (auto& p : passengers) {
    if (p.age == -1.0) {
        p.age = meanAge;
    }
}
std::cout << "Moyenne d'age calculee et appliquee : " << meanAge << std::endl;

    // ========== ETAPE 4 : NORMALISATION MIN-MAX ==========
    // Mise à l'échelle de l'âge entre 0 et 1
    // Formule : (valeur - min) / (max - min)
    float minAge = 1000.0f, maxAge = 0.0f;
    for (const auto& p : passengers) {
        if (p.age < minAge) minAge = p.age;
        if (p.age > maxAge) maxAge = p.age;
    }

    for (auto& p : passengers) {
        p.age = (p.age - minAge) / (maxAge - minAge);
    }
    std::cout << "Normalisation Min-Max appliquee (age entre 0 et 1)" << std::endl;


// =====================================ETAPE 5 : PREDICTION KNN (K=3) ============================================

    std::cout << "Lancement des predictions KNN (K=3)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    int correct_predictions = 0;
    int K = 3; 

    for (int i = 0; i < passengers.size(); i++) {
        std::vector<std::pair<float, int>> distances;

        for (int j = 0; j < passengers.size(); j++) {
            if (i == j) continue; // Ne pas se comparer à soi-même
            float dist = calculateDistance(passengers[i], passengers[j]);
            distances.push_back({dist, passengers[j].survived});
        }

        // Trier pour trouver les plus proches
        std::sort(distances.begin(), distances.end());

        // Vote des K voisins
        int votes = 0;
        for (int k = 0; k < K; k++) {
            votes += distances[k].second;
        }
        int prediction = (votes > K/2) ? 1 : 0;

        if (prediction == passengers[i].survived) {
            correct_predictions++;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;

    // --- RESULTATS ---
    float accuracy = (float)correct_predictions / passengers.size() * 100;
    std::cout << "Precision de l'IA : " << accuracy << "%" << std::endl;
    std::cout << "Temps de calcul (Serial) : " << duration.count() << " secondes" << std::endl;

    return 0;
}
