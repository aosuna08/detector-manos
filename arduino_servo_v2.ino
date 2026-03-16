#include <Servo.h>

Servo miServo;
int servoPin = 9;
int ledPin = 13;  // LED integrado para feedback

void setup() {
  Serial.begin(9600);
  pinMode(ledPin, OUTPUT);
  
  miServo.attach(servoPin);
  miServo.write(0);  // Posición inicial en 0 grados
  
  digitalWrite(ledPin, HIGH);  // Indicar que está listo
  delay(500);
  digitalWrite(ledPin, LOW);
  
  Serial.println("Arduino listo - Enviar numeros 1-5");
}

void loop() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    
    // Procesar diferentes formatos
    int repeticiones = 0;
    if (input.length() == 1 && input[0] >= '1' && input[0] <= '5') {
      repeticiones = input[0] - '0';
    } else if (input.startsWith("MOVE:")) {
      repeticiones = input.substring(5).toInt();
    } else {
      repeticiones = input.toInt();
    }
    
    // Validar rango
    if (repeticiones >= 1 && repeticiones <= 5) {
      Serial.print("Ejecutando ");
      Serial.print(repeticiones);
      Serial.println(" movimientos");
      
      // Feedback visual
      digitalWrite(ledPin, HIGH);
      
      for (int i = 0; i < repeticiones; i++) {
        moverServoCompleto();
        delay(200);  // Pequeña pausa entre repeticiones
      }
      
      // Volver a posición inicial
      miServo.write(0);
      digitalWrite(ledPin, LOW);
      
      Serial.println("Completado");
      
    } else if (repeticiones > 0) {
      Serial.println("Error: Solo numeros 1-5");
    }
  }
}

void moverServoCompleto() {
  // Movimiento suave de 0 a 180 grados
  for (int angulo = 0; angulo <= 180; angulo += 3) {
    miServo.write(angulo);
    delay(8);
  }
  
  delay(200);  // Pausa en posición final
  
  // Movimiento suave de 180 a 0 grados
  for (int angulo = 180; angulo >= 0; angulo -= 3) {
    miServo.write(angulo);
    delay(8);
  }
  
  delay(200);  // Pausa en posición inicial
}
