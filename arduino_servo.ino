#include <Servo.h>

Servo myservo;
int servoPin = 9;  // Pin PWM para el servo

void setup() {
  Serial.begin(9600);
  myservo.attach(servoPin);
  myservo.write(90);  // Posición inicial (centro)
  Serial.println("Arduino listo para recibir comandos");
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    
    if (command.startsWith("MOVE:")) {
      int repetitions = command.substring(5).toInt();
      
      if (repetitions > 0 && repetitions <= 5) {
        Serial.print("Moviendo servo ");
        Serial.print(repetitions);
        Serial.println(" veces");
        
        for (int i = 0; i < repetitions; i++) {
          // Media vuelta de ida (0 a 180)
          for (int pos = 90; pos <= 180; pos += 5) {
            myservo.write(pos);
            delay(15);
          }
          
          // Media vuelta de regreso (180 a 0)
          for (int pos = 180; pos >= 0; pos -= 5) {
            myservo.write(pos);
            delay(15);
          }
          
          // Volver al centro
          for (int pos = 0; pos <= 90; pos += 5) {
            myservo.write(pos);
            delay(15);
          }
          
          delay(500);  // Pequeña pausa entre repeticiones
        }
        
        Serial.println("Movimiento completado");
        myservo.write(90);  // Volver al centro
      }
    }
  }
}
